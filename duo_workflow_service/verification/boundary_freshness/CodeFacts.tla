------------------------------ MODULE CodeFacts ------------------------------
(* Every value here comes from one place in the code. When covered code changes, update the value
  from the code and rerun check.sh. One tick is 15 minutes.
  SYNC holds the commits these values were last confirmed against.
  Assumed, not modelled: every mint's caller holds a claim Rails signed for that request. Rails signs a fresh token
  for each request with a 1-hour ttl and caches nothing (gitlab ee/lib/cloud_connector/tokens.rb issue_token), and
  each service refuses a token it issued itself (disallowed_issuers in ai_gateway/api/v1/code/user_access_token.py
  and duo_workflow_service/server.py). Each refuses the other's too, while
  their service names differ: see ServicesAcceptEachOthersTokens below. *)
EXTENDS Naturals

\* ai-gateway ai_gateway/api/v1/code/user_access_token.py: user_access_token calls TokenAuthority.encode with no
\* ttl, so the gitlab_cloud_connector 3.33.0 default in token_authority.py applies: ttl=timedelta(hours=1).
IdeTokenTTL == 4

\* ai-gateway .runway/ai-gateway/runway.yml: request_timeout is 600 seconds, so Cloud Run ends a gateway request after
\* 10 minutes. That rounds up to one tick, so the model lets a request run up to 5 minutes longer than it can.
GatewayRequestCap == 1

\* ai-gateway duo_workflow_service/server.py: GenerateToken mints with the same TokenAuthority.encode default.
FlowTokenTTL == 4

\* ai-gateway duo_workflow_service/server.py: _PROPAGATED_EXTRA_CLAIMS holds MODEL_BOUNDARY_CLAIM, and
\* GenerateToken copies the caller's boundary into the flow token.
FlowTokenCarriesBoundary == TRUE

\* gitlab ee/lib/gitlab/llm/ai_gateway/code_suggestions_client.rb: direct_access_token_cache_key puts every
\* level's policy version in the cache key. Every boundary save goes through replace_lists, which bumps the
\* version (ee/app/models/ai/model_boundary.rb).
IdeCacheKeyHasPolicyVersions == TRUE

\* The same key leaves out the hosting switches. UpdateHostingService saves them on Ai::Setting and bumps no policy
\* version (gitlab ee/app/services/ai/model_boundary/update_hosting_service.rb), while the claim carries them
\* (claim.rb, Claim#body). This is the open finding in README.md: set it to TRUE once the key holds them.
IdeCacheKeyHasHostingSwitch == FALSE

\* gitlab_cloud_connector 3.33.0: a token a service signs names that service as its audience (TokenAuthority.encode),
\* and each service refuses any other audience (CompositeProvider.authenticate). The names come from
\* CLOUD_CONNECTOR_SERVICE_NAME, and docs/auth.md and .runway/ give the two services different ones. So this holds while
\* the names differ, whichever keys each trusts. With TRUE a re-mint breaks rule 1 (Remint.cfg).
ServicesAcceptEachOthersTokens == FALSE

\* ai-gateway .runway/duo-workflow-svc/runway-production.yml: request_timeout is 3600 seconds, so Cloud Run ends a
\* stream after 1 hour. The EKS deployment (.runway/duo-workflow-svc-eks) sets no such limit, so this doesn't describe
\* it. ChatCap.cfg shows rule 1 breaking with a longer cap.
\* Workhorse stops a detached run sooner, at 55 minutes, the tighter bound in code: defaultDetachedRunLimit in
\* workhorse/internal/ai_assist/duoworkflow/detached_transport.go. The model uses Cloud Run's hour.
ChatStreamCap == 4

\* The same request_timeout applies to any ExecuteWorkflow stream opened directly with a token from GenerateToken. No
\* GitLab client opens one at SYNC (Rule1Freshness.tla, Flows).
FlowStreamCap == 4

\* ai-gateway duo_workflow_service/server.py: when a boundary governs the stream, end_run_at_token_expiry cancels
\* the run at the expiry of the token the stream opened with, with no leeway. authentication_interceptor.py sets
\* stream_token_expires_at_ctx only when the token or header carries a boundary. This holds only while
\* DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED isn't "false" (_boundary_token_expiry_enabled in server.py); with it
\* false the value is FALSE, and rule 1 breaks (KillSwitch.cfg).
DwsEndsGovernedStreamAtTokenExpiry == TRUE

\* For the configs that break a fact on purpose, such as KillSwitch.cfg and ChatCap.cfg.
Yes == TRUE
No  == FALSE
SeventyFiveMinutes == 5
=============================================================================
