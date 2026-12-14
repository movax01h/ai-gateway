# JWT claim parsing and signing key loading shared between ai_gateway and duo_workflow_service

from lib.jwt.feature_enablement import (
    FEATURE_ENABLEMENT_TYPE_CLAIM,
    MAX_FEATURE_ENABLEMENT_TYPE_LENGTH,
    parse_feature_enablement_type,
    resolve_feature_enablement_type,
)
from lib.jwt.instance_id import (
    instance_uid_claim,
    is_customers_dot_issuer,
    trusted_instance_id,
)
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
    applied_policy_versions,
    boundary_in_header,
    model_boundary_claim_from_header,
    resolve_model_boundary,
)
from lib.jwt.paid_credit_models import (
    PAID_CREDIT_MODELS_ALLOWED_CLAIM,
    paid_credit_models_allowed_from_claims_extra,
)
from lib.jwt.root_namespace import (
    GITLAB_ROOT_NAMESPACE_ID_CLAIM,
    MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR,
    lacks_saas_root_namespace_claim,
    parse_root_namespace_id,
    root_namespace_id_from_claims_extra,
    root_namespace_id_from_header,
)
from lib.jwt.self_hosted_models import (
    SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM,
    self_hosted_model_fingerprint,
    self_hosted_model_fingerprints_from_claims_extra,
)
from lib.jwt.signing_key import load_signing_key
from lib.jwt.user_identity import (
    GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM,
    GITLAB_BILLING_SUBJECT_ID_CLAIM,
    GITLAB_GLOBAL_USER_ID_CLAIM,
    GITLAB_SUBJECT_TYPE_CLAIM,
    GITLAB_USER_ID_CLAIM,
    billing_subject_global_user_id_from_claims_extra,
    billing_subject_id_from_claims_extra,
    global_user_id_from_claims_extra,
    global_user_id_from_header,
    parse_opaque_str,
    parse_user_id,
    subject_type_from_claims_extra,
    subject_type_from_header,
    user_id_from_claims_extra,
    user_id_from_header,
)

__all__ = [
    "FEATURE_ENABLEMENT_TYPE_CLAIM",
    "GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM",
    "GITLAB_BILLING_SUBJECT_ID_CLAIM",
    "GITLAB_GLOBAL_USER_ID_CLAIM",
    "GITLAB_ROOT_NAMESPACE_ID_CLAIM",
    "GITLAB_SUBJECT_TYPE_CLAIM",
    "GITLAB_USER_ID_CLAIM",
    "MAX_FEATURE_ENABLEMENT_TYPE_LENGTH",
    "MISSING_SAAS_ROOT_NAMESPACE_CLAIM_ERROR",
    "MODEL_BOUNDARY_APPLIED_HEADER",
    "MODEL_BOUNDARY_CLAIM",
    "MODEL_BOUNDARY_HEADER",
    "PAID_CREDIT_MODELS_ALLOWED_CLAIM",
    "SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM",
    "applied_policy_versions",
    "billing_subject_global_user_id_from_claims_extra",
    "billing_subject_id_from_claims_extra",
    "boundary_in_header",
    "global_user_id_from_claims_extra",
    "global_user_id_from_header",
    "instance_uid_claim",
    "is_customers_dot_issuer",
    "lacks_saas_root_namespace_claim",
    "load_signing_key",
    "model_boundary_claim_from_header",
    "paid_credit_models_allowed_from_claims_extra",
    "parse_feature_enablement_type",
    "parse_opaque_str",
    "parse_root_namespace_id",
    "parse_user_id",
    "resolve_feature_enablement_type",
    "resolve_model_boundary",
    "root_namespace_id_from_claims_extra",
    "root_namespace_id_from_header",
    "self_hosted_model_fingerprint",
    "self_hosted_model_fingerprints_from_claims_extra",
    "subject_type_from_claims_extra",
    "subject_type_from_header",
    "trusted_instance_id",
    "user_id_from_claims_extra",
    "user_id_from_header",
]
