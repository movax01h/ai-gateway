---------------------------- MODULE Rule1Freshness ----------------------------
(* Rules 1 and 1b from README.md. One tick is 15 minutes.
  Code values live in CodeFacts.tla. Both rules are split by path, so an accepted exception or an open finding on
  one path doesn't hide a new break on another. *)
EXTENDS Naturals, CodeFacts

CONSTANTS Grace,         \* the promise: 1 hour
          MaxTime,
          MaxLoosenings, \* saves that lift a block, per run: keeps the state space finite
          Clients        \* which of "rails", "chat", "ide" and "flow" act in this run

\* A misspelt client would act in no run, and every rule would hold.
ASSUME Clients # {} /\ Clients \subseteq {"rails", "chat", "ide", "flow"}

NoTime == MaxTime + 20
Min(a, b) == IF a < b THEN a ELSE b

\* A client's actions read the boundary and the clock and change neither, and no client reads another's token. So
\* checking the clients in separate runs finds every break that checking them together would, in far fewer states. A
\* re-mint is the exception: it passes a token between services, so Remint.cfg runs both together.
\*
\* The model follows one GitLab-hosted model, "the model". A model nothing blocks can't be late or refused, so a
\* second one adds no behaviour. parentBlocks and childBlocks are the saved rows of two levels of one chain, such as a
\* root group and a project. hostedOff is the GitLab-hosted switch in Where models run.
\* tAt is when the model last became blocked, lAt when it last became allowed (NoTime: never).
VARIABLES now, flag, parentBlocks, childBlocks, hostedOff, tAt, lAt, loosenings,
          ide, req, cache, ci, web, flow,
          lateVia, wrongVia, refusesTooLong

boundary == <<flag, parentBlocks, childBlocks, hostedOff, tAt, lAt, loosenings>>
clients  == <<ide, req, cache, ci, web, flow>>
results  == <<lateVia, wrongVia, refusesTooLong>>
vars     == <<now, boundary, clients, results>>

\* ---- What Rails signs into a claim or header: the union of every level's saved rows, read for every claim
\* (gitlab chain.rb, Chain#boundaries and #union), and the hosting switch (claim.rb, Claim#body). A child can't lift
\* its parent's block. With the flag off there is no claim.
NoClaim == {"noClaim"}
CurrentClaim ==
  IF ~flag THEN NoClaim
  ELSE (IF parentBlocks \/ childBlocks THEN {"list"} ELSE {}) \cup (IF hostedOff THEN {"hosting"} ELSE {})
Blocked == flag /\ (parentBlocks \/ childBlocks \/ hostedOff)
\* A missing claim changes nothing.
Refuses(c) == c \cap {"list", "hosting"} # {}

\* stale: asked for before the model was last allowed again. old: minted before the model was last blocked.
\* preFlag: minted while the flag was off, the accepted exception's token. keyMatches: no save has changed the
\* cache key since the token was cached.
NoIde    == [has |-> FALSE, claim |-> {}, exp |-> 0, stale |-> FALSE, cached |-> FALSE]
NoReq    == [open |-> FALSE, claim |-> {}, exp |-> 0, closeBy |-> 0]
NoCache  == [has |-> FALSE, claim |-> {}, exp |-> 0, keyMatches |-> FALSE]
NoCi     == [has |-> FALSE, claim |-> {}, exp |-> 0, stale |-> FALSE, old |-> FALSE, preFlag |-> FALSE]
NoWeb    == [open |-> FALSE, claim |-> {}, closeBy |-> 0, stale |-> FALSE]
NoFlow   == [open |-> FALSE, claim |-> {}, closeBy |-> 0, stale |-> FALSE, old |-> FALSE, preFlag |-> FALSE]

\* Every call to the model goes through here. p names the path, so each part of a rule can be checked on its own.
\* Rule 1: a call that runs more than an hour after the model was blocked is late.
\* Rule 1b: refusing the model while the boundary allows it is wrong when the client asked for its token or stream
\* after the model was allowed again. One it asked for earlier may keep refusing, but only for an hour.
Call(p, c, stale) ==
  LET late  == ~Refuses(c) /\ Blocked /\ now > tAt + Grace
      wrong == Refuses(c) /\ ~Blocked
  IN
    /\ lateVia' = IF late THEN lateVia \cup {p} ELSE lateVia
    /\ wrongVia' = IF wrong /\ ~stale THEN wrongVia \cup {p} ELSE wrongVia
    /\ refusesTooLong' = (refusesTooLong \/ (wrong /\ stale /\ now > lAt + Grace))
    /\ UNCHANGED <<now, boundary, clients>>

Init ==
  /\ now = 0 /\ flag \in BOOLEAN /\ parentBlocks = FALSE /\ childBlocks = FALSE /\ hostedOff = FALSE
  /\ tAt = NoTime /\ lAt = NoTime /\ loosenings = 0
  /\ ide = NoIde /\ req = NoReq /\ cache = NoCache /\ ci = NoCi /\ web = NoWeb /\ flow = NoFlow
  /\ lateVia = {} /\ wrongVia = {} /\ refusesTooLong = FALSE

\* ---- Changes to the boundary. f, p, c and h are the new flag, parent row, child row and hosting switch. newKey:
\* the change gives the IDE token cache a new key.
Change(f, p, c, h, newKey) ==
  LET will == f /\ (p \/ c \/ h)
      tightens == ~Blocked /\ will
      loosens  == Blocked /\ ~will
  IN
    /\ flag' = f /\ parentBlocks' = p /\ childBlocks' = c /\ hostedOff' = h
    /\ tAt' = IF tightens THEN now ELSE tAt
    /\ lAt' = IF loosens THEN now ELSE lAt
    /\ ide' = [ide EXCEPT !.stale = ide.has /\ (@ \/ loosens)]
    /\ cache' = [cache EXCEPT !.keyMatches = @ /\ ~newKey]
    /\ ci' = [ci EXCEPT !.stale = ci.has /\ (@ \/ loosens), !.old = ci.has /\ (@ \/ tightens)]
    /\ web' = [web EXCEPT !.stale = web.open /\ (@ \/ loosens)]
    /\ flow' = [flow EXCEPT !.stale = flow.open /\ (@ \/ loosens), !.old = flow.open /\ (@ \/ tightens)]
    /\ UNCHANGED <<now, req, results>>

Lifts == loosenings < MaxLoosenings /\ loosenings' = loosenings + 1
Adds  == UNCHANGED loosenings

\* Every boundary save goes through replace_lists, which bumps the level's policy version (model_boundary.rb). The
\* versions are in the cache key.
ParentBlocks   == ~parentBlocks /\ Adds  /\ Change(flag, TRUE, childBlocks, hostedOff, TRUE)
ParentUnblocks == parentBlocks  /\ Lifts /\ Change(flag, FALSE, childBlocks, hostedOff, TRUE)
ChildBlocks    == ~childBlocks  /\ Adds  /\ Change(flag, parentBlocks, TRUE, hostedOff, TRUE)
ChildUnblocks  == childBlocks   /\ Lifts /\ Change(flag, parentBlocks, FALSE, hostedOff, TRUE)

\* Moving a project or subgroup under a stricter parent counts as tightening. The key holds each row's id and version
\* (claim.rb, Claim#policy_versions), so the new parent's row changes it.
ProjectMovesUnderStricterParent == ParentBlocks

\* Where models run. The switch is saved outside the boundary rows (update_hosting_service.rb), so it bumps no
\* policy version.
HostingTurnsOff == ~hostedOff /\ Adds  /\ Change(flag, parentBlocks, childBlocks, TRUE, IdeCacheKeyHasHostingSwitch)
HostingTurnsOn  == hostedOff  /\ Lifts /\ Change(flag, parentBlocks, childBlocks, FALSE, IdeCacheKeyHasHostingSwitch)

\* The key names the boundary only while the flag is on, which IdeGetsCachedToken checks.
FlagTurnsOn  == ~flag /\ Adds  /\ Change(TRUE, parentBlocks, childBlocks, hostedOff, FALSE)
FlagTurnsOff == flag  /\ Lifts /\ Change(FALSE, parentBlocks, childBlocks, hostedOff, FALSE)

\* ---- Rails-signed requests: Rails signs a token or writes the header for each request
\* (gitlab cloud_connector/tokens.rb get and issue_token; gitlab/ai_gateway.rb cloud_connector_token and
\* add_model_boundary_header!). With GitLab-hosted models off Rails stops most requests before it sends them
\* (ai_gateway.rb gitlab_hosted_url!). The model lets them through to be refused, which only adds behaviour.
RailsCallsGateway == Call("rails", CurrentClaim, FALSE)

\* ---- Chat over the Workhorse websocket: Rails builds the headers once per connection
\* (connection_config_service.rb grpc_headers).
ChatOpensStream ==
  /\ ~web.open
  /\ web' = [open |-> TRUE, claim |-> CurrentClaim, closeBy |-> now + ChatStreamCap, stale |-> FALSE]
  /\ UNCHANGED <<now, boundary, ide, req, cache, ci, flow, results>>

ChatStreamCalls == web.open /\ now <= web.closeBy /\ Call("chat", web.claim, web.stale)

ChatStreamEnds == web.open /\ web' = NoWeb /\ UNCHANGED <<now, boundary, ide, req, cache, ci, flow, results>>

\* ---- IDEs and CLIs: the gateway mints a token that carries the claim. Beside a CustomersDot token, it signs in
\* the boundary header; from other issuers, it copies the claim (user_access_token in user_access_token.py). Rails
\* mints and caches the token with GitLab-hosted models off too: access_token_url doesn't read the switch, and the
\* request is refused only afterwards (code_suggestions.rb direct_access, model_details.base_url).
IdeGetsNewToken ==
  /\ ide' = [has |-> TRUE, claim |-> CurrentClaim, exp |-> now + IdeTokenTTL, stale |-> FALSE, cached |-> FALSE]
  /\ cache' = [has |-> TRUE, claim |-> CurrentClaim, exp |-> now + IdeTokenTTL, keyMatches |-> TRUE]
  /\ UNCHANGED <<now, boundary, req, ci, web, flow, results>>

\* A hit needs the key the token was cached under (code_suggestions_client.rb direct_access_token_cache_key). The IDE
\* asked for a token now, so the one it gets counts as fresh.
IdeGetsCachedToken ==
  /\ cache.has /\ now < cache.exp
  /\ IdeCacheKeyHasPolicyVersions => cache.keyMatches /\ (cache.claim = NoClaim) = ~flag
  /\ ide' = [has |-> TRUE, claim |-> cache.claim, exp |-> cache.exp, stale |-> FALSE, cached |-> TRUE]
  /\ UNCHANGED <<now, boundary, req, cache, ci, web, flow, results>>

\* A refusal that comes only from the hosting switch in a cached token is the open finding (README.md).
IdePath == IF ide.cached /\ ide.claim = {"hosting"} THEN "ideCachedHosting" ELSE "ide"

\* The gateway authenticates every HTTP request. "<=" assumes some expiry leeway (not checked).
IdeCallsGateway == ide.has /\ now <= ide.exp /\ Call(IdePath, ide.claim, ide.stale)

\* It authenticates once per request and keeps that boundary until the request ends (authentication.py). A provider
\* call that fails is retried without another look at the token (litellm.py acompletion_with_retry), so a slow request
\* can call the model after its token expired. That is an open finding (README.md). A refused request makes no call. A
\* request Rails signs has the same gap and can't be late: its boundary is minutes old when the request ends.
IdeSendsSlowRequest ==
  /\ ide.has /\ now <= ide.exp /\ ~req.open
  /\ req' = [open |-> TRUE, claim |-> ide.claim, exp |-> ide.exp, closeBy |-> now + GatewayRequestCap]
  /\ UNCHANGED <<now, boundary, ide, cache, ci, web, flow, results>>

IdeRequestRetries ==
  /\ req.open /\ now <= req.closeBy /\ ~Refuses(req.claim)
  /\ Call(IF now > req.exp THEN "ideRetryAfterExpiry" ELSE "ide", req.claim, FALSE)

\* ---- Flows: any client that opens an ExecuteWorkflow stream with a token from GenerateToken, which copies the claim
\* into the token (server.py GenerateToken). No GitLab client does at the pinned commits: the CI runtime and the flow
\* config check mint one and never open a stream with it (covered.txt). These actions over-approximate, which can
\* only add violations.
FlowJobGetsToken ==
  /\ ci' = [has |-> TRUE,
            claim |-> IF FlowTokenCarriesBoundary THEN CurrentClaim ELSE NoClaim,
            exp |-> now + FlowTokenTTL, stale |-> FALSE, old |-> FALSE, preFlag |-> ~flag]
  /\ UNCHANGED <<now, boundary, ide, req, cache, web, flow, results>>

\* DWS checks the token and reads the boundary once, when the stream opens
\* (authentication_interceptor.py intercept_service). Nothing reads it again during the stream.
FlowOpensStream ==
  /\ ci.has /\ now <= ci.exp /\ ~flow.open
  \* DWS ends a governed stream at its token's expiry. A token with no claim is not governed, so its
  \* stream runs to the cap. Only a token minted while the flag was off is the accepted exception: a
  \* token minted with the flag on that carries no claim is a break on its own path.
  /\ flow' = [open |-> TRUE, claim |-> ci.claim,
              closeBy |-> IF DwsEndsGovernedStreamAtTokenExpiry /\ ci.claim # NoClaim
                          THEN Min(now + FlowStreamCap, ci.exp)
                          ELSE now + FlowStreamCap,
              stale |-> ci.stale, old |-> ci.old, preFlag |-> ci.preFlag]
  /\ UNCHANGED <<now, boundary, ide, req, cache, ci, web, results>>

\* Which part of rule 1 a flow call answers to: a token from before the model was last blocked, one from after it, or
\* the accepted exception. Read at the call, since the boundary can tighten again while a stream is open.
FlowPath ==
  IF flow.preFlag THEN "flowPreFlagToken" ELSE IF flow.old THEN "flowOldToken" ELSE "flowNewToken"

FlowStreamCalls == flow.open /\ now <= flow.closeBy /\ Call(FlowPath, flow.claim, flow.stale)

FlowStreamEnds == flow.open /\ flow' = NoFlow /\ UNCHANGED <<now, boundary, ide, req, cache, ci, web, results>>

\* ---- A mint that accepts a token the other service signed. The new token copies the old claim and gets a fresh hour
\* (TokenAuthority.encode). Off in CodeFacts.tla, which says what that rests on. Remint.cfg turns it on.
GenerateTokenAcceptsGatewayToken ==
  /\ ServicesAcceptEachOthersTokens /\ ide.has /\ now <= ide.exp
  /\ ci' = [has |-> TRUE, claim |-> ide.claim, exp |-> now + FlowTokenTTL, stale |-> ide.stale, old |-> TRUE,
            preFlag |-> ide.claim = NoClaim]
  /\ UNCHANGED <<now, boundary, ide, req, cache, web, flow, results>>

GatewayAcceptsFlowToken ==
  /\ ServicesAcceptEachOthersTokens /\ ci.has /\ now <= ci.exp
  /\ ide' = [has |-> TRUE, claim |-> ci.claim, exp |-> now + IdeTokenTTL, stale |-> ci.stale, cached |-> FALSE]
  /\ UNCHANGED <<now, boundary, req, cache, ci, web, flow, results>>

\* ---- Time. Expired tokens and capped streams drop out.
TimePasses ==
  /\ now < MaxTime /\ now' = now + 1
  /\ ide' = IF now' > ide.exp THEN NoIde ELSE ide
  /\ req' = IF now' > req.closeBy THEN NoReq ELSE req
  /\ cache' = IF now' > cache.exp THEN NoCache ELSE cache
  /\ ci' = IF now' > ci.exp THEN NoCi ELSE ci
  /\ web' = IF now' > web.closeBy THEN NoWeb ELSE web
  /\ flow' = IF now' > flow.closeBy THEN NoFlow ELSE flow
  /\ UNCHANGED <<boundary, results>>

Done == now = MaxTime /\ UNCHANGED vars

Next ==
  \/ ParentBlocks \/ ParentUnblocks \/ ChildBlocks \/ ChildUnblocks \/ ProjectMovesUnderStricterParent
  \/ HostingTurnsOff \/ HostingTurnsOn \/ FlagTurnsOn \/ FlagTurnsOff
  \/ "rails" \in Clients /\ RailsCallsGateway
  \/ "chat" \in Clients /\ (ChatOpensStream \/ ChatStreamCalls \/ ChatStreamEnds)
  \/ "ide" \in Clients /\ (IdeGetsNewToken \/ IdeGetsCachedToken \/ IdeCallsGateway
                        \/ IdeSendsSlowRequest \/ IdeRequestRetries)
  \/ "flow" \in Clients /\ (FlowJobGetsToken \/ FlowOpensStream \/ FlowStreamCalls \/ FlowStreamEnds)
  \/ GenerateTokenAcceptsGatewayToken \/ GatewayAcceptsFlowToken
  \/ TimePasses \/ Done

Spec == Init /\ [][Next]_vars

\* Accepted exception: a stream on a token minted while the flag was off carries no boundary (README.md).
AcceptedExceptions == {"flowPreFlagToken"}
\* Open findings, not accepted (README.md): a cached IDE token keeps the hosting switch it was minted with, and a
\* request that is still running when its token expires can call the model again.
OpenFindings == {"ideCachedHosting", "ideRetryAfterExpiry"}

\* Rule 1, apart from its accepted exceptions and open findings: after T + 1 hour, no call runs a model the tightened
\* boundary blocks.
BlockedModelStopsWithinTheHour == lateVia \ (AcceptedExceptions \cup {"ideRetryAfterExpiry"}) = {}

\* Rule 1 split by path. Together they say the same as the line above.
WithinTheHourViaRails             == "rails" \notin lateVia
WithinTheHourViaChat              == "chat" \notin lateVia
WithinTheHourViaIde               == lateVia \cap {"ide", "ideCachedHosting"} = {}
WithinTheHourViaFlowNewToken      == "flowNewToken" \notin lateVia
\* The open finding on a slow request, kept as a check that is expected to break until the gateway stops the retry.
WithinTheHourViaIdeRetry          == "ideRetryAfterExpiry" \notin lateVia
\* A flow token given out before T must not open a stream that outlives the hour.
WithinTheHourViaFlowTokenFromBefore == "flowOldToken" \notin lateVia
\* The accepted exception, kept as a check that is expected to break so it stays visible.
WithinTheHourViaPreFlagToken == "flowPreFlagToken" \notin lateVia

\* Rule 1b, as signed off: a request made with a fresh token is never refused a model the boundary allows.
AllowedModelsNeverRefused == wrongVia \ OpenFindings = {}
\* The open finding, kept as a check that is expected to break until the cache key changes.
HostingChangeReachesCachedTokens == "ideCachedHosting" \notin wrongVia

\* Tokens and streams from before the model was allowed again stop refusing it within the hour.
OldTokensStopRefusingWithinTheHour == ~refusesTooLong
=============================================================================
