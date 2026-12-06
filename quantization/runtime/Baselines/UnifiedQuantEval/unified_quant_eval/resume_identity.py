"""Stable evaluation identity for the verified outer AE runner."""
import hashlib
import json
import re


def evaluation_resume_id(payload, method, outer_identity=None):
    if outer_identity is not None:
        if not re.fullmatch(r'[0-9a-f]{64}', outer_identity):
            raise ValueError('N4LA_AE_EVAL_IDENTITY must be a SHA256 run identity')
        # Outer identity covers model/cache/calibration bytes, source and all
        # options. Cache save vs load is only an execution transition within
        # this same run; method remains explicit for multiple-method callers.
        payload = {'verified_outer_identity': outer_identity, 'method': method}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode('utf-8')).hexdigest()[:24]
