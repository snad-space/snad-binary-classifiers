How the training samples are selected
=====================================

Both classifiers use object IDs to match labels to DR23 features. They
apply the same initial tag filters to objects in the SNAD Anomaly
Knowledge Base (AKB).

**Real–bogus.** Among the selected AKB objects, those tagged ``artefact``
are class 0. The rest are class 1.

**Supernova.** The default positive sample consists of 674 supernovae
from the ZTF Bright Transient Survey (BTS) selected after visual
inspection of their DR23 light curves. The negative sample has two groups.

* AKB objects that pass the initial filters, excluding BTS positives
  and objects tagged ``SN``, ``SNIa``, ``SLSN`` or ``CCSN``.
* 10,000 objects drawn without replacement from outside both catalogues.
  The trainer assumes these unlabelled objects are negatives.

Each positive carries 1,000 times the weight of a negative. Because of
this weighting and the sample composition, use the SN score to rank
candidates. Estimating survey probabilities requires calibration.

**Validation.** Both trainers report accuracy, ROC AUC and F1 across
five shuffled folds. The SN split is stratified. When mean accuracy
exceeds 0.7, the trainers export the first fold's forest, following
the original analysis.
