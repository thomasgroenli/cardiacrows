"""The one place the solver package is named. Everything else imports from here."""
import os
import sys

_VKJET = os.environ.get("VKJET", os.path.expanduser("~/projects/vkjet"))
if _VKJET and os.path.isdir(_VKJET) and _VKJET not in sys.path:
    sys.path.insert(0, _VKJET)

from vkjet.context import Context                                   # noqa: E402,F401
from vkjet.data import (Axes, make_rows, data_operator, save_rows,   # noqa: E402,F401
                        load_rows, merge_row_sets, rows_hash)
from vkjet.eqrow import (OperatorTable, gather_fields_jet, SLOT_VAL,  # noqa: E402,F401
                         SLOT_DT, SLOT_DX, SLOT_DY, SLOT_DZ, SLOT_DXX, SLOT_DZZ)
from vkjet.rowfit import fit_rows                                   # noqa: E402,F401
from vkjet.apply import ApplyForward                                # noqa: E402,F401
from vkjet.report import Reporter, as_reporter                     # noqa: E402,F401
