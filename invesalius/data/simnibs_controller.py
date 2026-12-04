"""SimNIBS job requests and the sequential simulation queue."""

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
        self.queue = []
        self.run_number = 0

    def start(self, kind, **request):
        self.ensure_available()
        self.running = kind
        try:
            Publisher.sendMessage(_RUN_TOPICS[kind], **request)
        except Exception:
            self.reset()
            raise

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

    def queue_simulations(self, runs, **configuration):
        self.ensure_available()
        self.queue = [
            {
                **configuration,
                "name": run["name"],
                "output_dir": run["output_dir"],
                "matsimnibs": run["matsimnibs"],
            }
            for run in runs
        ]
        self.run_number = 0

    def start_next(self):
        self.ensure_available()
        run = self.queue.pop(0)
        request = run.copy()
        request.pop("name")
        self.run_number += 1
        self.start("sim", **request)
        return run

    def finish(self):
        self.running = None

    def cancel(self, kind):
        topic = "SimNIBS: Cancel charm" if kind == "charm" else "SimNIBS: Cancel simulation"
        Publisher.sendMessage(topic)
        pending = len(self.queue)
        self.queue.clear()
        self.finish()
        return pending

    def reset(self):
        self.finish()
        self.queue.clear()
        self.run_number = 0
