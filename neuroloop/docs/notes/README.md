# Smoke-test notes

* `v1.0_superseded/`: first smoke results. **Withdrawn.** The v1.0 generator let the
  rule "pick the route with fewer hops" score 85.6%, and the smoke models used that
  shortcut (route accuracy about 85%, both costs right in only 1-2% of traces).
* `v1.1_smoke/`: smoke run on the corrected task (hop-balanced, SOLVE token, QUICK
  variant, structure-disjoint splits). The model **fails gate G1** (route accuracy
  about 0.65, exact costs about 0.01), so these files only show that every pipeline
  stage runs end to end. They are not findings.
