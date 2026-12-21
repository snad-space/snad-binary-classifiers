Update data and models
======================

Update labels
-------------

Training reads the installed AKB snapshot and the vetted BTS sample by
default. To use a fresh AKB export, save it alongside the training inputs.

.. code-block:: bash

   curl -fL https://akb.ztf.snad.space/objects/ -o akb.json

Each JSON record needs an integer ``oid`` and a list of ``tags``.
For new SN positives, prepare a CSV named ``vetted.csv`` with an ``OID``
column and one confirmed, visually checked object per row. The raw BTS
crossmatch includes candidates that did not pass inspection.

Pass ``--akb akb.json`` to either trainer and ``--bts vetted.csv`` to the SN
trainer. Omit either option to keep its packaged catalogue. Each run matches
the labels to the current OID file.

Update features
---------------

Take the three matching files from `SNAD feature sets <https://snad.space/features/>`_
under ``dr23-features``. The examples below use shorter local names.

.. list-table::
   :header-rows: 1

   * - Source
     - Local name
   * - ``sid_snad_clf_r_100.dat``
     - ``oids.dat``
   * - ``feature_snad_clf_r_100.dat``
     - ``features.dat``
   * - ``feature_snad_clf_r_100.name``
     - ``features.name``

When adding a feature, append its values to each row and its name to
the end of the names file. Keep the OIDs aligned with the rows. Retrain
after changing column definitions or order.

Train and apply a new model
---------------------------

Use the full training catalogue. A single field may contain too few
labelled objects. These commands write new models to the current directory.

.. code-block:: bash

   snad-train-rb oids.dat features.dat features.name rb.onnx --akb akb.json
   snad-train-sn oids.dat features.dat features.name sn.onnx --akb akb.json --bts vetted.csv

For a new field, use its own OIDs and features in training column order.

.. code-block:: bash

   snad-run-rb dr23_oid_820.dat dr23_feature_820.dat features.name rb.onnx rb-820.dat
   snad-run-sn dr23_oid_820.dat dr23_feature_820.dat features.name sn.onnx sn-820.dat
