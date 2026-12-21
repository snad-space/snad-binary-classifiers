Score one ZTF object
====================

This example uses the first row of the archived SN training table and the
published ONNX model. Run it from the repository root with Python 3.10 or later.

.. code-block:: bash

   python -m pip install .

Write the 47 feature columns preceding ``oid`` to a binary file. The columns
after ``oid`` contain labels and earlier predictions.

.. code-block:: bash

   python - <<'PY'
   import csv
   from pathlib import Path
   import numpy as np

   with open("sn_clf/data/train_data_big.csv") as f:
       rows = csv.reader(f)
       header, row = next(rows), next(rows)
   n = header.index("oid")
   np.array([row[n]], dtype=np.uint64).tofile("oids.dat")
   np.array(row[:n], dtype=np.float32).tofile("features.dat")
   Path("features.name").write_text("\n".join(header[:n]) + "\n")
   PY

Run the classifier and read the score for OID ``647209400024306``.

.. code-block:: bash

   snad-run-sn oids.dat features.dat features.name sn_clf/models/SNclf_dr23.onnx sn.dat
   python -c 'import numpy as np; print(np.fromfile("sn.dat", np.float32).round(2))'

The expected result is ``[0.89]``. This checks the installation and column
order. Use held-out objects to measure performance.
