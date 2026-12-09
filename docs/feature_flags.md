# Feature Flags

See this [doc](https://docs.gitlab.com/ee/development/ai_features/index.html#push-feature-flags-to-ai-gateway).

## Prevent a feature flag for a specific GitLab realm

You can prevent a feature flag for a specific GitLab realm by the `AIGW_FEATURE_FLAGS__DISALLOWED_FLAGS` setting.

For example, if you want to prevent the `expanded_ai_logging` feature flag on self-managed realm,
[update your application settings file](./application_settings.md#how-to-update-application-settings) as the following:

```shell
AIGW_FEATURE_FLAGS__DISALLOWED_FLAGS='{"self-managed": ["expanded_ai_logging"]}'
```

## Feature flags in tests

The root `conftest.py` resets `current_feature_flag_context` before and after every test, in every pytest tree (`tests/`, `ai/features/**/tests/`, `agent_tests/` and `litellm_param_tests/`), with the autouse `reset_feature_flag_context` fixture. A flag that one test enables cannot leak into another test.

To enable flags in a test, use the `enable_feature_flags` fixture instead of a bare `current_feature_flag_context.set(...)`:

```python
def test_logging(enable_feature_flags):
    with enable_feature_flags(FeatureFlag.EXPANDED_AI_LOGGING):
        ...
```
