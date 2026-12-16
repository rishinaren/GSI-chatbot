from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standards_rag.admin_access import (
    AccountDirectory,
    AccountLookup,
    AdminAccessError,
    AdminRecord,
    AdminRegistry,
    InMemoryAdminStore,
)
from standards_rag.membership import PlaceholderMemberDirectory


class FakeAccounts(AccountDirectory):
    """Stands in for Cognito + the member directory."""

    def __init__(self, known: set[str], *, checkable: bool = True) -> None:
        super().__init__()
        self._known = known
        self._checkable = checkable

    def find(self, email: str) -> AccountLookup:
        address = email.strip().lower()
        if not self._checkable:
            return AccountLookup(found=False, checkable=False, detail="Cognito is not configured")
        if address in self._known:
            return AccountLookup(found=True, account_type="subscriber")
        return AccountLookup(found=False)


def _registry(known: set[str] | None = None, *, checkable: bool = True) -> AdminRegistry:
    return AdminRegistry(
        InMemoryAdminStore(),
        accounts=FakeAccounts(known or set(), checkable=checkable),
    )


class RootAdminTests(unittest.TestCase):
    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "Root@GSI.org, second@gsi.org"})
    def test_root_admins_are_matched_case_insensitively(self) -> None:
        registry = _registry()
        self.assertTrue(registry.is_admin("root@gsi.org"))
        self.assertTrue(registry.is_admin("  SECOND@gsi.org "))
        self.assertFalse(registry.is_admin("nobody@gsi.org"))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": ""})
    def test_no_configured_admins_means_nobody_is_one(self) -> None:
        registry = _registry()
        self.assertFalse(registry.is_admin("anyone@gsi.org"))
        self.assertFalse(registry.is_admin(""))
        self.assertFalse(registry.is_admin(None))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_a_root_admin_cannot_be_removed_through_the_api(self) -> None:
        registry = _registry()
        with self.assertRaises(AdminAccessError) as caught:
            registry.revoke("root@gsi.org", revoked_by="other@gsi.org")
        self.assertIn("service configuration", str(caught.exception))
        self.assertTrue(registry.is_admin("root@gsi.org"))


class GrantTests(unittest.TestCase):
    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_granting_an_existing_account_gives_access(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        self.assertFalse(registry.is_admin("colleague@gsi.org"))

        granted = registry.grant("Colleague@GSI.org", granted_by="root@gsi.org")
        self.assertEqual(granted["email"], "colleague@gsi.org")
        self.assertEqual(granted["granted_by"], "root@gsi.org")
        self.assertTrue(registry.is_admin("colleague@gsi.org"))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_an_email_without_an_account_is_refused(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        with self.assertRaises(AdminAccessError) as caught:
            registry.grant("stranger@nowhere.com", granted_by="root@gsi.org")
        self.assertIn("could not find an account", str(caught.exception))
        self.assertFalse(registry.is_admin("stranger@nowhere.com"))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_a_failed_lookup_is_not_reported_as_a_missing_account(self) -> None:
        """"We could not check" must never read as "they do not exist"."""
        registry = _registry({"colleague@gsi.org"}, checkable=False)
        with self.assertRaises(AdminAccessError) as caught:
            registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        self.assertEqual(caught.exception.status_code, 503)
        self.assertIn("could not check", str(caught.exception))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_junk_input_is_refused(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        for value in ("", "   ", "not-an-email"):
            with self.assertRaises(AdminAccessError):
                registry.grant(value, granted_by="root@gsi.org")

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_granting_twice_is_refused_clearly(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        with self.assertRaises(AdminAccessError) as caught:
            registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        self.assertIn("already manages", str(caught.exception))


class RevokeTests(unittest.TestCase):
    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_revoking_removes_access(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        registry.revoke("colleague@gsi.org", revoked_by="root@gsi.org")
        self.assertFalse(registry.is_admin("colleague@gsi.org"))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_you_cannot_revoke_yourself(self) -> None:
        """Guards the one-granted-admin case from locking themselves out."""
        registry = _registry({"colleague@gsi.org"})
        registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        with self.assertRaises(AdminAccessError) as caught:
            registry.revoke("colleague@gsi.org", revoked_by="Colleague@GSI.org")
        self.assertIn("your own access", str(caught.exception))
        self.assertTrue(registry.is_admin("colleague@gsi.org"))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_revoking_someone_who_has_no_access_is_a_404(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        with self.assertRaises(AdminAccessError) as caught:
            registry.revoke("colleague@gsi.org", revoked_by="root@gsi.org")
        self.assertEqual(caught.exception.status_code, 404)


class ListingTests(unittest.TestCase):
    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_people_marks_which_rows_can_be_removed(self) -> None:
        registry = _registry({"colleague@gsi.org"})
        registry.grant("colleague@gsi.org", granted_by="root@gsi.org")
        rows = {row["email"]: row for row in registry.people()}

        self.assertEqual(rows["root@gsi.org"]["source"], "root")
        self.assertFalse(rows["root@gsi.org"]["removable"])
        self.assertEqual(rows["colleague@gsi.org"]["source"], "granted")
        self.assertTrue(rows["colleague@gsi.org"]["removable"])

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "colleague@gsi.org"})
    def test_someone_promoted_to_root_is_listed_once(self) -> None:
        store = InMemoryAdminStore()
        store.add_admin(AdminRecord(email="colleague@gsi.org", granted_by="root@gsi.org"))
        registry = AdminRegistry(store, accounts=FakeAccounts(set()))
        rows = registry.people()
        self.assertEqual([row["email"] for row in rows], ["colleague@gsi.org"])
        self.assertEqual(rows[0]["source"], "root")

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_a_storage_outage_denies_rather_than_grants(self) -> None:
        class BrokenStore(InMemoryAdminStore):
            def list_admins(self):
                raise RuntimeError("DynamoDB unavailable")

        registry = AdminRegistry(BrokenStore(), accounts=FakeAccounts(set()))
        self.assertFalse(registry.is_admin("colleague@gsi.org"))
        self.assertTrue(registry.is_admin("root@gsi.org"))  # root still works


class MemberDirectoryLookupTests(unittest.TestCase):
    def test_the_placeholder_directory_can_confirm_a_member_exists(self) -> None:
        directory = PlaceholderMemberDirectory.with_demo_seed()
        self.assertTrue(directory.exists("member@gsi.org"))
        self.assertTrue(directory.exists("  MEMBER@GSI.ORG "))
        self.assertFalse(directory.exists("someone@else.com"))

    def test_a_directory_without_exists_is_reported_as_uncheckable(self) -> None:
        """The real GSI directory is not wired up yet; that is not "no account"."""

        class LegacyDirectory:
            def verify(self, email, password):
                return None

        result = AccountDirectory(member_directory=LegacyDirectory())._member_lookup("a@b.com")
        self.assertFalse(result.found)
        self.assertFalse(result.checkable)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Beta testers
# ---------------------------------------------------------------------------

from standards_rag.admin_access import (  # noqa: E402
    BETA_TESTER_PARTITION,
    BetaTesterRegistry,
    is_live_site,
)

LIVE = "https://main.d1new0h0uf5on.amplifyapp.com"
TEST_SITE = "https://dev.d1new0h0uf5on.amplifyapp.com"


def _testers(known: set[str] | None = None, *, checkable: bool = True) -> BetaTesterRegistry:
    return BetaTesterRegistry(
        InMemoryAdminStore(),
        accounts=FakeAccounts(known or set(), checkable=checkable),
    )


class BetaTesterTests(unittest.TestCase):
    def test_granting_an_existing_account_makes_them_a_tester(self) -> None:
        testers = _testers({"tester@gatech.edu"})
        self.assertFalse(testers.is_beta_tester("tester@gatech.edu"))

        granted = testers.grant("Tester@GATECH.edu", granted_by="root@gsi.org")
        self.assertEqual(granted["email"], "tester@gatech.edu")
        self.assertEqual(granted["role"], "beta_tester")
        self.assertTrue(testers.is_beta_tester(" TESTER@gatech.edu "))

    @mock.patch.dict("os.environ", {"GSI_ADMIN_EMAILS": "root@gsi.org"})
    def test_a_tester_is_not_an_admin(self) -> None:
        admins = _registry({"tester@gatech.edu"})
        testers = BetaTesterRegistry(InMemoryAdminStore(), accounts=FakeAccounts({"tester@gatech.edu"}))
        testers.grant("tester@gatech.edu", granted_by="root@gsi.org")
        self.assertFalse(admins.is_admin("tester@gatech.edu"))
        self.assertNotIn("tester@gatech.edu", [row["email"] for row in admins.people()])

    def test_an_email_without_an_account_is_refused(self) -> None:
        testers = _testers()
        with self.assertRaises(AdminAccessError) as caught:
            testers.grant("nobody@gatech.edu", granted_by="root@gsi.org")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertFalse(testers.is_beta_tester("nobody@gatech.edu"))

    def test_a_failed_lookup_is_not_reported_as_a_missing_account(self) -> None:
        testers = _testers(checkable=False)
        with self.assertRaises(AdminAccessError) as caught:
            testers.grant("tester@gatech.edu", granted_by="root@gsi.org")
        self.assertEqual(caught.exception.status_code, 503)

    def test_granting_twice_is_refused_clearly(self) -> None:
        testers = _testers({"tester@gatech.edu"})
        testers.grant("tester@gatech.edu", granted_by="root@gsi.org")
        with self.assertRaises(AdminAccessError) as caught:
            testers.grant("tester@gatech.edu", granted_by="root@gsi.org")
        self.assertIn("already a beta tester", str(caught.exception))

    def test_revoking_removes_the_role(self) -> None:
        testers = _testers({"tester@gatech.edu"})
        testers.grant("tester@gatech.edu", granted_by="root@gsi.org")
        testers.revoke("tester@gatech.edu")
        self.assertFalse(testers.is_beta_tester("tester@gatech.edu"))
        with self.assertRaises(AdminAccessError) as caught:
            testers.revoke("tester@gatech.edu")
        self.assertEqual(caught.exception.status_code, 404)

    def test_people_lists_testers_with_their_role(self) -> None:
        testers = _testers({"a@gatech.edu", "b@gatech.edu"})
        testers.grant("b@gatech.edu", granted_by="root@gsi.org")
        testers.grant("a@gatech.edu", granted_by="root@gsi.org")
        rows = testers.people()
        self.assertEqual([row["email"] for row in rows], ["a@gatech.edu", "b@gatech.edu"])
        self.assertTrue(all(row["role"] == "beta_tester" and row["removable"] for row in rows))
        self.assertEqual(rows[0]["granted_by"], "root@gsi.org")

    def test_a_storage_outage_reads_as_not_a_tester(self) -> None:
        class BrokenStore(InMemoryAdminStore):
            def list_admins(self):
                raise RuntimeError("DynamoDB unavailable")

        testers = BetaTesterRegistry(BrokenStore(), accounts=FakeAccounts(set()))
        self.assertFalse(testers.is_beta_tester("tester@gatech.edu"))

    def test_tester_rows_live_in_their_own_partition(self) -> None:
        item = AdminRecord(email="tester@gatech.edu").to_item(
            partition=BETA_TESTER_PARTITION, prefix="BETA#", record_type="beta_tester"
        )
        self.assertEqual(item["user_id"], "__beta_testers__")
        self.assertEqual(item["conversation_id"], "BETA#tester@gatech.edu")
        self.assertEqual(item["record_type"], "beta_tester")
        # The admin default is unchanged.
        self.assertEqual(AdminRecord(email="x@gsi.org").to_item()["user_id"], "__admins__")


@mock.patch.dict("os.environ", {"LIVE_SITE_ORIGINS": ""}, clear=False)
class TestSiteOnlyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.testers = _testers({"tester@gatech.edu"})
        self.testers.grant("tester@gatech.edu", granted_by="root@gsi.org")

    @mock.patch.dict("os.environ", {"LIVE_SITE_ORIGINS": LIVE})
    def test_a_tester_cannot_sign_in_on_the_live_site(self) -> None:
        self.assertFalse(self.testers.allowed_on("tester@gatech.edu", LIVE))
        self.assertFalse(self.testers.allowed_on("Tester@Gatech.edu", LIVE + "/"))

    @mock.patch.dict("os.environ", {"LIVE_SITE_ORIGINS": LIVE})
    def test_a_tester_can_sign_in_on_the_test_site_and_locally(self) -> None:
        self.assertTrue(self.testers.allowed_on("tester@gatech.edu", TEST_SITE))
        self.assertTrue(self.testers.allowed_on("tester@gatech.edu", "http://localhost:5173"))
        self.assertTrue(self.testers.allowed_on("tester@gatech.edu", None))

    @mock.patch.dict("os.environ", {"LIVE_SITE_ORIGINS": LIVE})
    def test_everyone_else_is_unaffected_on_the_live_site(self) -> None:
        self.assertTrue(self.testers.allowed_on("member@gsi.org", LIVE))

    def test_the_default_live_site_is_main(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertTrue(is_live_site(LIVE))
            self.assertFalse(is_live_site(TEST_SITE))
            self.assertFalse(is_live_site(""))


try:  # The API checks need FastAPI's test client (httpx), which is optional.
    from fastapi.testclient import TestClient  # noqa: E402

    HAVE_TEST_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_TEST_CLIENT = False


@unittest.skipUnless(HAVE_TEST_CLIENT, "fastapi test client not installed")
class _ApiCase(unittest.TestCase):
    """Shared set-up: an in-memory app with member@gsi.org as the one admin."""

    ENV = {
        "MEMBERSHIP_DEMO_MODE": "1",
        "GSI_ADMIN_EMAILS": "member@gsi.org",
        "LIVE_SITE_ORIGINS": LIVE,
        "DYNAMODB_CONVERSATIONS_TABLE": "",
        "USE_PINECONE": "0",
        "AUTH_REQUIRED": "0",
        "MEMBERSHIP_DEMO_MEMBERS": '[{"email": "tester@gsi.org", "password": "tester-pass-1"}]',
    }

    def setUp(self) -> None:
        patcher = mock.patch.dict("os.environ", self.ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        from standards_rag.api import create_app
        from standards_rag.retrieval import InMemoryStandardsStore

        self.client = TestClient(create_app(InMemoryStandardsStore(), InMemoryStandardsStore()))
        token = self._login("member@gsi.org", "member1234")["access_token"]
        self.admin = {"Authorization": f"Bearer {token}"}

    def _login(self, email: str, password: str, origin: str = TEST_SITE):
        response = self.client.post(
            "/auth/member/login",
            json={"email": email, "password": password},
            headers={"Origin": origin},
        )
        return response.json() if response.status_code == 200 else response


@unittest.skipUnless(HAVE_TEST_CLIENT, "fastapi test client not installed")
class AccessApiTests(_ApiCase):
    def test_an_admin_can_make_someone_a_tester_and_see_them_listed(self) -> None:
        granted = self.client.post(
            "/admin/people", json={"email": "tester@gsi.org", "role": "beta_tester"}, headers=self.admin
        )
        self.assertEqual(granted.status_code, 200, granted.text)
        listing = self.client.get("/admin/people", headers=self.admin).json()
        self.assertEqual([row["email"] for row in listing["beta_testers"]], ["tester@gsi.org"])
        self.assertNotIn("tester@gsi.org", [row["email"] for row in listing["people"]])

        tester_token = self._login("tester@gsi.org", "tester-pass-1")["access_token"]
        config = self.client.get(
            "/admin/config", headers={"Authorization": f"Bearer {tester_token}"}
        ).json()
        self.assertTrue(config["is_beta_tester"])
        self.assertFalse(config["is_admin"])

        removed = self.client.delete(
            "/admin/people/tester%40gsi.org?role=beta_tester", headers=self.admin
        )
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertEqual(self.client.get("/admin/people", headers=self.admin).json()["beta_testers"], [])

    def test_a_tester_is_turned_away_on_the_live_site_only(self) -> None:
        self.client.post(
            "/admin/people", json={"email": "tester@gsi.org", "role": "beta_tester"}, headers=self.admin
        )
        refused = self._login("tester@gsi.org", "tester-pass-1", origin=LIVE)
        self.assertEqual(refused.status_code, 403)
        self.assertIn("test site", refused.json()["detail"])
        self.assertIn("access_token", self._login("tester@gsi.org", "tester-pass-1"))
        # Admins and everyone else still sign in on the live site.
        self.assertIn("access_token", self._login("member@gsi.org", "member1234", origin=LIVE))

    def test_an_unknown_role_is_refused(self) -> None:
        response = self.client.post(
            "/admin/people", json={"email": "tester@gsi.org", "role": "owner"}, headers=self.admin
        )
        self.assertEqual(response.status_code, 400)


@unittest.skipUnless(HAVE_TEST_CLIENT, "fastapi test client not installed")
class FeedbackFormApiTests(_ApiCase):
    ANSWERS = {"accuracy": 4, "level_fit": "about_right", "usefulness": 5, "comment": "Good."}

    def _tester_headers(self) -> dict[str, str]:
        token = self._login("tester@gsi.org", "tester-pass-1")["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_only_testers_and_admins_can_send_the_form(self) -> None:
        refused = self.client.post("/feedback/form", json=self.ANSWERS, headers=self._tester_headers())
        self.assertEqual(refused.status_code, 403)

        self.client.post(
            "/admin/people", json={"email": "tester@gsi.org", "role": "beta_tester"}, headers=self.admin
        )
        sent = self.client.post("/feedback/form", json=self.ANSWERS, headers=self._tester_headers())
        self.assertEqual(sent.status_code, 200, sent.text)

        listing = self.client.get("/admin/feedback/forms", headers=self.admin).json()
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["responses"][0]["user_email"], "tester@gsi.org")
        self.assertEqual(listing["accuracy_average"], 4.0)

    def test_testers_cannot_read_the_responses(self) -> None:
        self.client.post(
            "/admin/people", json={"email": "tester@gsi.org", "role": "beta_tester"}, headers=self.admin
        )
        response = self.client.get("/admin/feedback/forms", headers=self._tester_headers())
        self.assertEqual(response.status_code, 403)

    def test_an_incomplete_form_is_refused(self) -> None:
        response = self.client.post("/feedback/form", json={"accuracy": 4}, headers=self.admin)
        self.assertEqual(response.status_code, 400)
