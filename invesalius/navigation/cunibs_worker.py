"""Run the optional cuNIBS solver in its own Python environment."""

import struct
import sys
import warnings
from importlib.metadata import version


def run(mesh_path, coil_name, didt):
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # The parent reads only protocol messages from stdout.
    try:
        import numpy as np
        from cunibs import Coil, CoilIntersectsHeadWarning, CoilPose, HeadMesh, Subject

        if version("cunibs") == "0.6.0":
            from cunibs import mesh as mesh_format
            from cunibs.fem.assembly import TISSUE_CONDUCTIVITY

            # shortcut: cuNIBS 0.6 lacks these SimNIBS labels, remove when supported upstream.
            mesh_format.VOLUME_KEY_TO_LABEL.update({11: "cartilage", 12: "fat"})
            mesh_format._VOLUME_KEYS = np.array(
                list(mesh_format.VOLUME_KEY_TO_LABEL), dtype=np.int32
            )
            TISSUE_CONDUCTIVITY.update({11: 0.88, 12: 0.078})

        mesh = HeadMesh.load(mesh_path)
        cortex = mesh.surface(1002)
        nodes, connectivity = np.unique(cortex.ravel(), return_inverse=True)
        with Subject(mesh) as subject:
            coil = Coil.load(coil_name)
            # VTK uses file node order. The solver publishes in spatial order.
            order = subject.node_order
            solver_indices = np.argsort(order)[nodes]
            output.write(b"ok\n" + struct.pack("<II", len(nodes), len(cortex)))
            output.write(mesh.nodes_mm[nodes].astype("<f4").tobytes())
            output.write(connectivity.astype("<i4").tobytes())
            output.flush()

            for raw_pose in iter(lambda: sys.stdin.buffer.read(128), b""):
                pose = CoilPose(np.frombuffer(raw_pose, "<f8").reshape(4, 4))
                with warnings.catch_warnings():
                    warnings.simplefilter("error", CoilIntersectsHeadWarning)
                    try:
                        result = subject.simulate(coil, pose, didt, nodal=True)
                    except CoilIntersectsHeadWarning:
                        output.write(b"skip\n")
                        output.flush()
                        continue

                values = np.linalg.norm(result.nodal_field("gray_matter")[solver_indices], axis=1)
                if not np.isfinite(values).all():
                    raise ValueError("The cortical surface includes nodes outside gray matter.")
                output.write(b"ok\n")
                output.write(values.astype("<f4", copy=False).tobytes())
                output.flush()
    except Exception as error:
        output.write((" ".join(str(error).splitlines()) + "\n").encode("utf-8", errors="replace"))
        output.flush()
        raise


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]))
