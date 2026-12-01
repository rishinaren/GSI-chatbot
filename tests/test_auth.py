import unittest

from standards_rag import auth
from standards_rag.auth import (
    AuthConfig,
    AuthenticatedUser,
    AuthError,
    _map_cognito_error_message,
    auth_public_config,
    authenticate_bearer_token,
    load_auth_config_from_env,
)


class CognitoErrorMappingTests(unittest.TestCase):
    def test_username_exists(self) -> None:
        message = _map_cognito_error_message(
            "User already exists",
            error_type="UsernameExistsException",
        )
        self.assertIn("already exists", message)

    def test_invalid_password(self) -> None:
        message = _map_cognito_error_message(
            "Password did not conform with policy",
            error_type="InvalidPasswordException",
        )
        self.assertIn("8 characters", message)

    def test_code_mismatch(self) -> None:
        message = _map_cognito_error_message(
            "Invalid verification code provided",
            error_type="CodeMismatchException",
        )
        self.assertIn("verification code", message.lower())


class AuthPublicConfigTests(unittest.TestCase):
    def test_includes_signup_enabled(self) -> None:
        public = auth_public_config(load_auth_config_from_env())
        self.assertIn("signup_enabled", public)


class MembershipOnlySessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = auth._membership_validator
        self.config = AuthConfig(required=True, user_pool_id="pool", app_client_id="client", region="us-east-1")

    def tearDown(self) -> None:
        auth.register_membership_validator(self.previous)

    def test_membership_token_is_accepted(self) -> None:
        auth.register_membership_validator(lambda token: AuthenticatedUser(user_id="member:a@b.org"))
        user = authenticate_bearer_token("Bearer session", config=self.config)
        self.assertEqual(user.user_id, "member:a@b.org")

    def test_other_tokens_are_refused_without_trying_cognito(self) -> None:
        auth.register_membership_validator(lambda token: None)
        with self.assertRaises(AuthError) as ctx:
            authenticate_bearer_token("Bearer a-cognito-id-token", config=self.config)
        self.assertEqual(ctx.exception.status_code, 401)


class AuthRequiredWithoutCognitoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = auth._membership_validator
        self.config = AuthConfig(required=True, user_pool_id=None, app_client_id=None, region=None)

    def tearDown(self) -> None:
        auth.register_membership_validator(self.previous)

    def test_missing_header_is_refused(self) -> None:
        with self.assertRaises(AuthError):
            authenticate_bearer_token(None, config=self.config)

    def test_unknown_token_is_refused(self) -> None:
        for validator in (None, lambda token: None):
            auth.register_membership_validator(validator)
            with self.assertRaises(AuthError):
                authenticate_bearer_token("Bearer anything", config=self.config)

    def test_not_required_still_allows_local_dev(self) -> None:
        auth.register_membership_validator(None)
        local = AuthConfig(required=False, user_pool_id=None, app_client_id=None, region=None)
        self.assertIsNone(authenticate_bearer_token(None, config=local))
        self.assertEqual(authenticate_bearer_token("Bearer x", config=local).user_id, "local-dev-user")


if __name__ == "__main__":
    unittest.main()
