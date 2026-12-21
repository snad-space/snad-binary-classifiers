How the samples differ
======================

The real–bogus classifier learns from AKB. After the tag exclusions in
``rb_labels``, ``artefact`` means class 0 and the remaining objects are
class 1. Its random forest has 831 trees and a maximum depth of 18.

The supernova classifier uses the 674 visually vetted BTS objects as
positives. Negatives come from two groups. The first is the eligible
AKB sample excluding ``SN``, ``SNIa``, ``SLSN``, ``CCSN`` and BTS positives.
The second is 10,000 objects drawn without replacement outside both
catalogues. The 100-tree forest gives a positive example 1,000 times
the weight of a negative one. Use the resulting score to rank candidates.
The weighting and the training class proportions affect its interpretation
as a probability in the survey.

Both trainers use seed 42 and five shuffled folds. The SN split is
stratified. Each command reports mean accuracy, ROC AUC and F1 with
their standard deviations. As in the original scripts, it exports the
first fold's forest if mean accuracy exceeds 0.7.
