"""SimNIBS job requests and target simulation results."""

from uuid import uuid4

import numpy as np

from invesalius.i18n import tr as _
from invesalius.pubsub import pub as Publisher

_RUN_TOPICS = {
    "charm": "SimNIBS: Run charm",
    "sim": "SimNIBS: Run simulation",
    "convert": "SimNIBS: Convert msh",
}


class SimnibsController:
    def __init__(self):
        self.running = None
        self.request_id = None
        self.completed_request_id = None
        self.target_run = None

    def start(self, kind, **request):
        self.ensure_available()
        self.running = kind
        self.request_id = uuid4().hex
        self.completed_request_id = None
        try:
            Publisher.sendMessage(_RUN_TOPICS[kind], request_id=self.request_id, **request)
        except Exception as exc:
            self.complete_target(error=str(exc))
            self.reset()
            raise

    def start_target(self, marker, **request):
        self.ensure_available()
        record = {
            "id": uuid4().hex,
            "coil": request["coil"],
            "didt": request["didt"],
            "m2m_dir": request["m2m_dir"],
            "matsimnibs": request["matsimnibs"],
            "pose": np.asarray(marker.coordinate, dtype=float).tolist(),
            "status": "running",
            "filepath": "",
        }
        marker.efield_simulations.append(record)
        self.target_run = (marker, record)
        Publisher.sendMessage_no_hook("Coil target simulations changed", marker=marker)
        try:
            self.start("sim", **request)
        except Exception as exc:
            self.complete_target(error=str(exc))
            self.reset()
            raise

    def complete_target(self, filepath=None, error=None):
        target_run, self.target_run = self.target_run, None
        if target_run is None:
            return None
        marker, record = target_run
        if not any(item is record for item in marker.efield_simulations):
            return None
        if not np.array_equal(marker.coordinate, record["pose"]):
            marker.clear_efield_simulations()
            return None
        record["status"] = "completed" if filepath else "failed" if error else "cancelled"
        record["filepath"] = filepath or ""
        record["error"] = error or ""
        Publisher.sendMessage_no_hook("Coil target simulations changed", marker=marker)
        return target_run

    def ensure_available(self):
        if self.running is not None:
            raise RuntimeError(_("Another SimNIBS operation is already running."))
        connections = []
        Publisher.sendMessage_no_hook(
            "Request remote connection status", callback=connections.append
        )
        if not any(connections) or Publisher.sendMessage_hook is None:
            raise ConnectionError(
                _("No remote server is connected. Start InVesalius with --remote-host.")
            )

    def finish(self):
        self.completed_request_id = self.request_id
        self.request_id = None
        self.running = None

    def accepts(self, request_id, kinds):
        return request_id is not None and request_id == self.request_id and self.running in kinds

    def cancel(self, kind):
        if self.running != kind:
            return
        topic = "SimNIBS: Cancel charm" if kind == "charm" else "SimNIBS: Cancel simulation"
        request_id = self.request_id
        self.reset()
        Publisher.sendMessage(topic, request_id=request_id)

    def reset(self):
        self.complete_target()
        self.finish()
        self.completed_request_id = None
