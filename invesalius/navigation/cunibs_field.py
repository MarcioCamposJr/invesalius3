"""Display the cortical cuNIBS magnitude for the main tracked coil."""

import struct
import subprocess
import threading
from contextlib import suppress
from pathlib import Path
from time import monotonic

import numpy as np
import wx
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonColor import vtkColorSeries
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkLookupTable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals, vtkWindowedSincPolyDataFilter

import invesalius.constants as const
from invesalius.data.coordinates import coordinates_to_transformation_matrix
from invesalius.data.imagedata_utils import convert_invesalius_to_world
from invesalius.data.slice_ import Slice
from invesalius.data.visualization.surface_map_visualizer import (
    ColorBar,
    SurfaceMap,
    SurfaceMapVisualizer,
)
from invesalius.i18n import tr as _
from invesalius.pubsub import pub as Publisher

# Tracker coil axes +Y, +X and -Z in SimNIBS order.
_COIL_AXES = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise RuntimeError(_("The cuNIBS worker stopped before sending a complete result."))
    return data


def _reply(stream):
    status = stream.readline()
    if status in (b"ok\n", b"skip\n"):
        return status == b"ok\n"
    raise RuntimeError(
        status.decode("utf-8", errors="replace").strip() or _("The cuNIBS worker exited.")
    )


class CuNIBSField:
    def __init__(self, worker_python, mesh, coil, didt, color_max, on_stop):
        slicer = Slice()
        if slicer.affine is None or slicer.matrix is None:
            raise ValueError(_("Open the MRI used to create the head mesh first."))
        self._affine, _, _ = slicer.get_world_to_invesalius_vtk_affine()
        x, y, z = (np.array(slicer.matrix.shape[::-1]) - 1) * slicer.spacing
        self._image_bounds = np.array([[0, -y, 0], [x, 0, z]])
        self._color_max = color_max
        self._on_stop = on_stop
        self._changed = threading.Condition()
        self._process = self._view = self._timer = None
        self._pending = self._result = self._last_pose = self._last_seen = None
        self._revision = 0
        self._closed = False

        Publisher.subscribe(self._on_pose, "Update coil pose")
        Publisher.subscribe(self._on_navigation, "Navigation status")
        Publisher.subscribe(self._on_coil_changed, "Main coil changed")
        command = [
            str(worker_python),
            str(Path(__file__).with_name("cunibs_worker.py")),
            str(mesh),
            coil,
            str(didt),
        ]
        threading.Thread(target=self._run, args=(command,), daemon=True).start()

    @property
    def running(self):
        return not self._closed

    def _on_pose(self, m_img, coord):
        if not np.isfinite(coord).all():
            return
        position, angles = convert_invesalius_to_world(coord[:3], coord[3:])
        if position[0] is None:
            return
        pose = coordinates_to_transformation_matrix(position, angles)
        pose[:3, :3] = pose[:3, :3] @ _COIL_AXES
        with self._changed:
            self._last_seen = monotonic()
            if not np.array_equal(pose, self._last_pose):
                self._last_pose = pose
                self._pending = self._revision, pose.astype("<f8", copy=False).tobytes()
                self._changed.notify()

    def _run(self, command):
        process = None
        try:
            with self._changed:
                if self._closed:
                    return
                self._process = process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            source, sink = process.stdout, process.stdin
            _reply(source)
            point_count, face_count = struct.unpack("<II", _read(source, 8))
            points = np.frombuffer(_read(source, point_count * 12), "<f4").reshape(-1, 3)
            faces = np.frombuffer(_read(source, face_count * 12), "<i4")
            wx.CallAfter(self._init_view, points, faces)

            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._closed or self._pending is not None)
                    if self._closed:
                        return
                    revision, pose = self._pending
                    self._pending = None
                sink.write(pose)
                sink.flush()
                values = None
                if _reply(source):
                    values = np.frombuffer(_read(source, point_count * 4), "<f4")
                with self._changed:
                    if revision == self._revision:
                        self._result = (values,)
        except (OSError, RuntimeError, ValueError) as error:
            wx.CallAfter(self._fail, str(error))
        finally:
            if process is not None:
                with suppress(OSError):
                    process.stdin.close()
                if process.poll() is None:
                    process.terminate()
                process.stdout.close()
                process.wait()

    def _init_view(self, points, faces):
        if self._closed:
            return
        points = points @ self._affine[:3, :3].T + self._affine[:3, 3]
        if (points.min(axis=0) < self._image_bounds[0] - 5).any() or (
            points.max(axis=0) > self._image_bounds[1] + 5
        ).any():
            self._fail(_("The cortical mesh lies outside the MRI. Open the matching MRI."))
            return

        mesh = vtkPolyData()
        vertices = vtkPoints()
        vertices.SetData(numpy_to_vtk(points.astype(np.float32), deep=True))
        cells = vtkCellArray()
        cells.SetData(3, numpy_to_vtk(faces, deep=True))
        mesh.SetPoints(vertices)
        mesh.SetPolys(cells)

        # Keep point IDs and topology so field values still map to the original FEM nodes.
        smoother = vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(mesh)
        smoother.SetNumberOfIterations(15)
        smoother.SetPassBand(0.1)
        smoother.NormalizeCoordinatesOn()
        smoother.BoundarySmoothingOff()
        normals = vtkPolyDataNormals()
        normals.SetInputConnection(smoother.GetOutputPort())
        normals.SplittingOff()
        normals.Update()
        mesh = normals.GetOutput()

        self._scalars = vtkFloatArray()
        self._scalars.SetName("cuNIBS E-field magnitude")
        self._scalars.SetNumberOfTuples(len(points))
        mesh.GetPointData().SetScalars(self._scalars)
        self._values = vtk_to_numpy(self._scalars)

        lut = vtkLookupTable()
        colors = vtkColorSeries()
        colors.SetColorScheme(colors.BREWER_SEQUENTIAL_BLUE_PURPLE_9)
        colors.BuildLookupTable(lut, colors.ORDINAL)
        bar = ColorBar(position=(0.82, 0.1), compact=False, title=_("cuNIBS |E| (V/m)"))
        self._view = SurfaceMapVisualizer(bar)
        self._view.set_map(
            SurfaceMap(mesh, lut, (0.0, self._color_max), "cuNIBS", "V/m", color_bar=bar)
        )
        self._view.actor.PickableOff()
        self._view.actor.GetProperty().SetColor(0.82, 0.81, 0.79)
        self._view.actor.GetProperty().SetInterpolationToPhong()
        Publisher.sendMessage("Add actors " + str(const.SURFACE), actors=self._view.actors)
        self._clear_field(_("cuNIBS: waiting for coil pose"))
        Publisher.sendMessage("Set volume view angle", view=const.VOL_ISO)
        Publisher.sendMessage("Render volume viewer")
        self._paint()

    def _paint(self):
        if self._closed:
            return
        with self._changed:
            result, self._result = self._result, None
        if self._last_seen is not None and monotonic() - self._last_seen > 1:
            self._clear_pose()
        elif result is not None:
            (values,) = result
            if values is None:
                self._clear_field(_("cuNIBS: coil intersects the scalp"))
            else:
                had_field = self._view.mapper.GetScalarVisibility()
                self._values[:] = values
                self._scalars.Modified()
                self._view.mapper.ScalarVisibilityOn()
                self._view.scalar_bar.SetVisibility(True)
                if not had_field:
                    Publisher.sendMessage(
                        "Update status text in GUI", label=_("cuNIBS E-field active")
                    )
                Publisher.sendMessage("Render volume viewer")
        if not self._closed:
            self._timer = wx.CallLater(33, self._paint)

    def _clear_field(self, message):
        if self._view is not None and self._view.mapper.GetScalarVisibility():
            self._view.mapper.ScalarVisibilityOff()
            self._view.scalar_bar.SetVisibility(False)
            Publisher.sendMessage("Render volume viewer")
        Publisher.sendMessage("Update status text in GUI", label=message)

    def _clear_pose(self):
        with self._changed:
            self._revision += 1
            self._last_seen = self._last_pose = self._pending = self._result = None
        self._clear_field(_("cuNIBS: waiting for coil pose"))

    def _on_navigation(self, nav_status, vis_status):
        if not nav_status:
            self._clear_pose()

    def _on_coil_changed(self, coil_name):
        self.stop()

    def _fail(self, message):
        if not self._closed:
            self.stop()
            wx.MessageBox(message, "cuNIBS", wx.OK | wx.ICON_ERROR)

    def stop(self):
        with self._changed:
            if self._closed:
                return
            self._closed = True
            self._changed.notify()
            process = self._process
        if process is not None and process.poll() is None:
            with suppress(OSError):
                process.stdin.close()
            with suppress(OSError):
                process.terminate()
        Publisher.unsubscribe_owner(self)
        if self._timer is not None:
            self._timer.Stop()
        self._clear_field(_("Ready"))
        self._on_stop()

    def dispose(self):
        self.stop()
        if self._view is not None:
            Publisher.sendMessage("Remove actors " + str(const.SURFACE), actors=self._view.actors)
            Publisher.sendMessage("Render volume viewer")
            self._view = None
