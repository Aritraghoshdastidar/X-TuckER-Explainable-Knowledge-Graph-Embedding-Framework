"""Pick the DAR variant from a validation proxy run (largest mean log-rank increase at k=1, faithful subset)."""
import json, sys
s = json.load(open(sys.argv[1]))["summary"]["methods"]
best = max((k for k in s if k.startswith("DAR-") and k.endswith("@1")),
           key=lambda k: s[k]["mean_log_rank_increase"][0])
print(best.split("@")[0].split("-", 1)[1])
