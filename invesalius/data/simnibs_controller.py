"""SimNIBS job requests and the sequential simulation queue."""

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
        self.running = kind
        Publisher.sendMessage(_RUN_TOPICS[kind], **request)

    def queue_simulations(self, runs, **configuration):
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
