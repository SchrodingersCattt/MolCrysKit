"""Identifier and serialisation settings for the experimental disorder decision model."""

# Schema tag written by ``DisorderModel.to_dict`` and
# ``DisorderEnumeration.to_dict``.  Bump the suffix on any change to the
# layout of those payloads or to the identifier rules below.
DISORDER_DECISION_MODEL_SCHEMA = "molcrys.disorder_decision_model.v1"

# A decision, orbit or alternative identifier spells out its source-site
# labels while they fit in this many characters.  A longer list is cut to
# its first labels and closed with a digest of the full list.
DISORDER_DECISION_ID_MAX_LABEL_CHARS = 48
DISORDER_DECISION_ID_HEAD_LABELS = 2
DISORDER_DECISION_ID_DIGEST_CHARS = 8
