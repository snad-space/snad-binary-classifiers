Score objects and train models
==============================

Score a field
-------------

Install the package with ``python -m pip install .`` from the repository root.
For field 820, take the following input files from
``dr23-features-collected_by_field`` in the
`SNAD feature sets <https://snad.space/features/>`_.

.. code-block:: bash

   snad-run-rb dr23_oid_820.dat dr23_feature_820.dat feature_snad_clf_r_100.name \
       rb_clf_V2/models/RBclf_dr23.onnx rb-820.dat
   snad-run-sn dr23_oid_820.dat dr23_feature_820.dat feature_snad_clf_r_100.name \
       sn_clf/models/SNclf_dr23.onnx sn-820.dat

Each output contains one ``float32`` score per object in input order.

Train a new model
-----------------

Use the files from ``dr23-features`` to include all fields. Each command
selects its training sample by object ID and trains only on those rows.

.. code-block:: bash

   snad-train-rb sid_snad_clf_r_100.dat feature_snad_clf_r_100.dat \
       feature_snad_clf_r_100.name rb.onnx
   snad-train-sn sid_snad_clf_r_100.dat feature_snad_clf_r_100.dat \
       feature_snad_clf_r_100.name sn.onnx

Pass the resulting ``rb.onnx`` or ``sn.onnx`` to the corresponding scoring
command above.

Update labels
-------------

Both trainers use the bundled labels by default. For current AKB labels,
download the catalogue and add ``--akb akb.json`` to either training command.

.. code-block:: bash

   curl -fL https://akb.ztf.snad.space/objects/ -o akb.json

To update the SN positives, visually inspect the light curves of the BTS
matches. Save the selected object IDs in the ``OID`` column of ``bts.csv``,
one per row. Add ``--bts bts.csv`` to ``snad-train-sn``.

Update features
---------------

Replace the matrix, object IDs and column names together, keeping each
row aligned with its ID and each column with its name. See :doc:`reference`.

To add a feature, append its value to each row and its name to the names
file. Retrain after changing any feature definition or column order.
Use the same columns in the same order when scoring.
