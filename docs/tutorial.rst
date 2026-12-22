Score one ZTF object
====================

Run these commands from the repository root with Python 3.10 or later.
The example uses the first row of the DR23 supernova training table.

.. code-block:: bash

   python -m pip install .

Write the object ID and the 47 features preceding it to the input files.

.. code-block:: bash

   python - <<'PY'
   import csv
   from pathlib import Path
   import numpy as np

   with open("sn_clf/data/train_data_big.csv") as f:
       rows = csv.reader(f)
       header, row = next(rows), next(rows)

   n = header.index("oid")
   Path("demo").mkdir(exist_ok=True)
   np.array([row[n]], dtype=np.uint64).tofile("demo/oids.dat")
   np.array(row[:n], dtype=np.float32).tofile("demo/features.dat")
   Path("demo/features.name").write_text("\n".join(header[:n]) + "\n")
   PY

Run both classifiers on object ``647209400024306``.

.. code-block:: bash

   snad-run-rb demo/oids.dat demo/features.dat demo/features.name \
       rb_clf_V2/models/RBclf_dr23.onnx demo/rb.dat
   snad-run-sn demo/oids.dat demo/features.dat demo/features.name \
       sn_clf/models/SNclf_dr23.onnx demo/sn.dat

   python - <<'PY'
   import numpy as np

   for name in ("rb", "sn"):
       print(name, np.fromfile(f"demo/{name}.dat", dtype=np.float32).round(2))
   PY

Expect ``[0.87]`` for RB and ``[0.89]`` for SN. Use held-out objects to
measure performance.
