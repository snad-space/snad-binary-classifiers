Commands and file formats
=========================

All paths are relative to the working directory unless absolute.
The model path includes the ``.onnx`` suffix.

.. code-block:: text

   snad-train-rb OIDS FEATURES NAMES MODEL [--akb JSON]
   snad-train-sn OIDS FEATURES NAMES MODEL [--akb JSON] [--bts CSV]
   snad-run-rb OIDS FEATURES NAMES MODEL OUTPUT [--concat]
   snad-run-sn OIDS FEATURES NAMES MODEL OUTPUT [--concat]

* ``OIDS`` holds one binary ``uint64`` per object.
* ``FEATURES`` holds a row-major ``float32`` matrix, one row per OID.
  Both binary inputs are headerless.
* ``NAMES`` lists one feature per line in matrix column order. Models
  exported by the package record that order. The archived ONNX models
  check only the input width, 47 for DR23 or 44 for the RB variant
  without the three ``chi2`` columns.
* ``OUTPUT`` holds one binary ``float32`` class-1 score per OID, in input
  order. RB scores real signals and SN scores supernovae.
* ``--concat`` writes the full matrix with an extra score column. For
  ``out.dat``, the companion ``out.name`` ends in ``RB_clf_proba`` or
  ``SN_clf_proba``.

Research utilities
------------------

``snad-download-lc OIDS BTS_CSV DIRECTORY`` downloads a DR23 light-curve
PNG for each matching OID. For visual inspection, use the unfiltered
``sn_clf/data/bts_crossmatched_2sec.csv`` as input.

``snad-leaf-accuracy OIDS FEATURES OUTPUT_CSV`` runs the isolation forest
experiment for seeds 1 through 100. Install its dependencies with
``python -m pip install '.[analysis]'``.
