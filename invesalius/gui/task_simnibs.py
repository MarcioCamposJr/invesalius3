# --------------------------------------------------------------------------
# Software:     InVesalius - Software de Reconstrucao 3D de Imagens Medicas
# Copyright:    (C) 2001  Centro de Pesquisas Renato Archer
# Homepage:     http://www.softwarepublico.gov.br
# Contact:      invesalius@cti.gov.br
# License:      GNU - GPL 2 (LICENSE.txt/LICENCA.txt)
# --------------------------------------------------------------------------
#    Este programa e software livre; voce pode redistribui-lo e/ou
#    modifica-lo sob os termos da Licenca Publica Geral GNU, conforme
#    publicada pela Free Software Foundation; de acordo com a versao 2
#    da Licenca.
#
#    Este programa eh distribuido na expectativa de ser util, mas SEM
#    QUALQUER GARANTIA; sem mesmo a garantia implicita de
#    COMERCIALIZACAO ou de ADEQUACAO A QUALQUER PROPOSITO EM
#    PARTICULAR. Consulte a Licenca Publica Geral GNU para obter mais
#    detalhes.
# --------------------------------------------------------------------------

import glob
import logging
import os
import re
import shutil
import sys
import tempfile

import numpy as np
import wx

import invesalius.constants as const
import invesalius.data.transformations as tr
import invesalius.session as ses
import invesalius.utils as utils
from invesalius.data import imagedata_utils, simnibs_efield
from invesalius.data.simnibs_controller import SimnibsController
from invesalius.gui import dialogs as dlg
from invesalius.i18n import tr as _
from invesalius.project import Project
from invesalius.pubsub import pub as Publisher

log = logging.getLogger(__name__)

_KEY_M2M_DIR = "simnibs_m2m_dir"
_KEY_SUBJECTS_DIR = "simnibs_subjects_dir"
_KEY_OUTPUT_DIR = "simnibs_output_dir"
_KEY_COIL_FILE = "simnibs_coil_file"
_KEY_T1_FILE = "simnibs_t1_file"
_KEY_T2_FILE = "simnibs_t2_file"
_KEY_EFIELD_FILE = "simnibs_efield_file"
_KEY_POSE_FILE = "simnibs_pose_file"

TOPIC_LOAD_RESULT = "Load SimNIBS efield into viewer"
TOPIC_SET_SURFACES = "Set SimNIBS efield surfaces"
TOPIC_EFIELD_PAINTED = "SimNIBS efield painted"
TOPIC_SURFACE_ADDED = "Update surface info in GUI"
TOPIC_SHOW_SURFACES = "Show multiple surfaces"
TOPIC_REMOVE_EFIELD = "Remove SimNIBS efield from viewer"
TOPIC_SET_OPACITY = "Set SimNIBS efield opacity"
TOPIC_SET_COLORMAP = "Set SimNIBS efield colormap"
TOPIC_SET_THRESHOLD = "Set SimNIBS efield threshold"
TOPIC_SET_HIGHLIGHT = "Set SimNIBS efield highlight"
TOPIC_EFIELD_LOADED = "SimNIBS efield loaded"
TOPIC_PROGRESS = "SimNIBS progress"
TOPIC_ERROR = "SimNIBS error"
TOPIC_CHARM_DONE = "Charm done"
TOPIC_COIL_POSE = "From Neuronavigation: Send coil pose"
TOPIC_SET_TARGET = "Set target"
TOPIC_UNSET_TARGET = "Unset target"
# The colour series the real-time E-field uses.
_VTK_COLORMAP = "BluePurple (E-field)"

# Columns = SimNIBS coil axes in InVesalius ones: y is +x (away from handle), z is -z (into head).
_AXES_INV_TO_SIMNIBS = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _matsimnibs_from_coord(coord):
    """Turn an InVesalius coil pose [x, y, z, alpha, beta, gamma] into a matsimnibs matrix."""
    if len(coord) != 6 or not np.all(np.isfinite(coord)):
        raise ValueError(_("Coil coordinates must contain six finite numbers."))
    position, orientation = imagedata_utils.convert_invesalius_to_world(
        position=coord[:3],
        orientation=coord[3:],
    )
    if position[0] is None:
        return None

    mat = tr.compose_matrix(angles=np.radians(orientation), translate=position)
    mat[:3, :3] = mat[:3, :3] @ _AXES_INV_TO_SIMNIBS
    return _validate_matsimnibs(mat)


def _validate_matsimnibs(mat):
    mat = np.asarray(mat, dtype=float)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(_("Coil pose must be a finite 4x4 matrix."))
    if not np.allclose(mat[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError(_("Coil pose must end with the row [0, 0, 0, 1]."))
    rotation = mat[:3, :3]
    # Allow rotation matrices exported with three decimal places.
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=5e-3, rtol=0) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=5e-3, rtol=0
    ):
        raise ValueError(_("Coil pose axes must form a rotation without scaling or reflection."))
    return mat


def _coil_markers() -> dict:
    """The coil poses of the marker list, as {display name: marker}."""
    from invesalius.data.markers.marker import MarkerType
    from invesalius.navigation.markers import MarkersControl

    poses = (MarkerType.COIL_TARGET, MarkerType.COIL_POSE)
    return {
        "{}: {}".format(marker.marker_id, marker.label or _("(unnamed)")): marker
        for marker in MarkersControl().list
        if marker.marker_type in poses and None not in marker.orientation
    }


def _find_charm() -> str | None:
    path = shutil.which("charm")
    if path:
        return path
    for root in [
        os.path.expanduser("~/SimNIBS-4.6"),
        os.path.expanduser("~/SimNIBS-4.5"),
        os.path.expanduser("~/SimNIBS-4"),
        os.path.expanduser("~/SimNIBS-3.2"),
        os.path.expanduser("~/.local"),
        "/usr/local",
        "/opt/simnibs",
    ]:
        candidate = os.path.join(root, "bin", "charm")
        if os.path.isfile(candidate):
            return candidate
    return None


def _simnibs_site_packages() -> str | None:
    charm_exe = _find_charm()
    if not charm_exe:
        return None

    simnibs_root = os.path.dirname(os.path.dirname(charm_exe))
    if sys.platform == "win32":
        candidates = glob.glob(os.path.join(simnibs_root, "simnibs_env", "Lib", "site-packages"))
    else:
        candidates = glob.glob(
            os.path.join(simnibs_root, "simnibs_env", "lib", "python*", "site-packages")
        )

    return candidates[0] if candidates else None


def _read_lut() -> dict:
    """Parse final_tissues_FreeSurferColorLUT.txt bundled with SimNIBS.
    Returns {label: (name, (r, g, b))}. Returns {} if SimNIBS is not installed locally.
    """
    sp = _simnibs_site_packages()
    if not sp:
        return {}
    lut_path = os.path.join(sp, "simnibs", "resources", "final_tissues_FreeSurferColorLUT.txt")
    if not os.path.isfile(lut_path):
        return {}
    result: dict = {}
    with open(lut_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                label = int(parts[0])
                name = parts[1]
                r, g, b = int(parts[2]), int(parts[3]), int(parts[4])
                result[label] = (name, (r, g, b))
            except ValueError:
                continue
    return result


def _label_info(present_labels: list) -> dict:
    """Return {label: (name, (r, g, b))} for each label.
    Names come from the SimNIBS LUT when available; unknown labels get tissue_N.
    """
    lut = _read_lut()
    result: dict = {}
    for label in present_labels:
        if label in lut:
            result[label] = lut[label]
        else:
            result[label] = (f"tissue_{label}", (200, 200, 200))
    return result


_SIM_OUT_PREFIX = "simnibs_simulation"
_MAX_TARGET_NAME = 40


def _subject_id_from_m2m(m2m_path: str) -> str:
    """Return <subjectID> from a .../m2m_<subjectID> folder, or "" if not an m2m folder."""
    name = os.path.basename(os.path.normpath(m2m_path))
    return name[4:] if name.lower().startswith("m2m_") else ""


def _sanitize_for_folder(name: str, limit: int = _MAX_TARGET_NAME) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned[:limit].rstrip("._-")


def _coil_model_name(coil_path: str) -> str:
    return os.path.splitext(os.path.basename(coil_path))[0]


def _derive_sim_output_dir(m2m_path: str, target_name: str = "", coil_name: str = "") -> str:
    """Default output folder for a given m2m folder, coil target and coil model."""
    if not m2m_path:
        return ""
    parent = os.path.dirname(os.path.normpath(m2m_path))
    parts = [_SIM_OUT_PREFIX]
    subject = _subject_id_from_m2m(m2m_path)
    if subject:
        parts.append(subject)
    parts += [part for part in map(_sanitize_for_folder, (target_name, coil_name)) if part]
    return os.path.join(parent, "_".join(parts))


class TaskPanel(wx.ScrolledWindow):
    def __init__(self, parent):
        wx.ScrolledWindow.__init__(self, parent, style=wx.TAB_TRAVERSAL)

        self.SetSize(wx.Size(400, 300))
        self.SetScrollRate(5, 5)

        inner_panel = InnerTaskPanel(self)

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(inner_panel, 1, wx.EXPAND | wx.GROW | wx.ALL, 0)
        self.SetSizer(sizer)
        self.Layout()
        self.Update()
        self.SetAutoLayout(1)


class InnerTaskPanel(wx.Panel):
    def __init__(self, parent):
        wx.Panel.__init__(self, parent)

        self.SetBackgroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_MENUBAR))

        self.session = ses.Session()
        self._m2m_path = None
        self._matsimnibs = None
        self._latest_matsimnibs = None
        self.execution = SimnibsController()
        self._active_simulation_id = None
        self._active_target_uuid = None
        # Coil poses of the marker list, as {display name: marker}.
        self._pose_markers: dict = {}
        # False once the user picks a simulation output folder by hand.
        self._sim_output_is_auto = True
        # Name of the active coil target, used to name the simulation folder.
        self._target_name = ""
        self._mask_index_by_name: dict[str, int] = {}
        self._efield_loaded = False
        # Names of the surfaces the E-field is painted on right now.
        self._efield_targets: list[str] = []
        # Set while waiting for surfaces to finish generating, to paint on one of them.
        self._retarget_on_new_surface = False
        self._painted_distance = simnibs_efield.EFIELD_SAMPLING_MAX_DISTANCE
        self._pulse_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._OnPulse, self._pulse_timer)
        self.Bind(wx.EVT_WINDOW_DESTROY, self._on_destroy)

        self._subscribe()
        self._build_ui()
        self._restore_paths()

    def _on_destroy(self, evt):
        if evt.GetEventObject() is self:
            self._StopPulse()
            Publisher.unsubscribe_owner(self)
            self.execution.reset()
            if self._active_target_uuid is not None:
                Publisher.sendMessage(TOPIC_REMOVE_EFIELD)
        evt.Skip()

    def _subscribe(self):
        Publisher.subscribe(self._on_efield_loaded, TOPIC_EFIELD_LOADED)
        Publisher.subscribe(self._on_progress, TOPIC_PROGRESS)
        Publisher.subscribe(self._on_remote_error, TOPIC_ERROR)
        Publisher.subscribe(self._on_charm_done, TOPIC_CHARM_DONE)
        Publisher.subscribe(self._on_coil_pose, TOPIC_COIL_POSE)
        Publisher.subscribe(self._on_set_target, TOPIC_SET_TARGET)
        Publisher.subscribe(self._on_unset_target, TOPIC_UNSET_TARGET)
        Publisher.subscribe(self._on_efield_painted, TOPIC_EFIELD_PAINTED)
        Publisher.subscribe(self._on_surface_added, TOPIC_SURFACE_ADDED)
        Publisher.subscribe(self._on_remote_connection, "Remote connection changed")
        Publisher.subscribe(self._on_close_project, "Close project data")
        Publisher.subscribe(self._on_open_nifti, "SimNIBS open nifti")
        Publisher.subscribe(self._on_project_state, "Enable state project")
        Publisher.subscribe(self._on_target_readiness, "Request SimNIBS target readiness")
        Publisher.subscribe(self.OnNewTargetSimulation, "SimNIBS: New target simulation")
        Publisher.subscribe(self.OnShowTargetSimulation, "SimNIBS: Show target simulation")
        Publisher.subscribe(self._on_target_simulations_removed, "Coil target simulations removed")
        Publisher.subscribe(self._on_target_simulations_removed, "Delete marker")
        Publisher.subscribe(self._on_markers_deleted, "Delete markers")

    def _on_project_state(self, state):
        if not state:
            return
        config = Project().simnibs.get("configuration", {})
        self.txt_m2m.SetValue(config.get(_KEY_M2M_DIR, ""))
        self._m2m_path = self.txt_m2m.GetValue() or None
        self._sim_output_is_auto = not bool(config.get(_KEY_OUTPUT_DIR))
        self.txt_sim_out.SetValue(config.get(_KEY_OUTPUT_DIR, ""))
        if config.get(_KEY_COIL_FILE):
            self._select_coil_path(config[_KEY_COIL_FILE])
        self._autofill_sim_output_dir()

    def _on_target_readiness(self, marker, callback):
        reason = ""
        if not self.txt_m2m.GetValue().strip():
            reason = _("Select a head model in the SimNIBS panel.")
        elif not self._selected_coil_path():
            reason = _("Select a SimNIBS coil model.")
        else:
            try:
                self.execution.ensure_available()
                if _matsimnibs_from_coord(marker.coordinate) is None:
                    reason = _("The project has no affine matrix.")
            except (RuntimeError, ConnectionError, TypeError, ValueError) as exc:
                reason = str(exc)
        callback(
            {"ready": not reason, "reason": reason, "active_result": self._active_simulation_id}
        )

    def OnNewTargetSimulation(self, marker):
        from invesalius.data.markers.marker import MarkerType

        if marker.marker_type != MarkerType.COIL_TARGET:
            return
        state = []
        self._on_target_readiness(marker, state.append)
        if not state[0]["ready"]:
            wx.MessageBox(state[0]["reason"], _("SimNIBS"), wx.ICON_WARNING)
            return
        coil = self._selected_coil_path()
        model = self.txt_m2m.GetValue().strip()
        dialog = dlg.SimnibsTargetSimulationDialog(
            self, marker, os.path.basename(model), _coil_model_name(coil), self.txt_didt.GetValue()
        )
        try:
            if dialog.ShowModal() != wx.ID_OK:
                return
            mat = _matsimnibs_from_coord(marker.coordinate)
            if mat is None:
                self._warn_no_affine()
                return
            output = self._output_dir_for(self.txt_sim_out.GetValue().strip(), marker.label, True)
            if not output:
                raise ValueError(_("Select an output folder in the SimNIBS panel."))
            self.execution.start_target(
                marker,
                m2m_dir=model,
                output_dir=output,
                coil=coil,
                didt=dialog.didt,
                overwrite=False,
                matsimnibs=mat.tolist(),
            )
        except (RuntimeError, ConnectionError, TypeError, ValueError) as exc:
            wx.MessageBox(str(exc), _("SimNIBS"), wx.ICON_WARNING)
            return
        finally:
            dialog.Destroy()
        self.gauge_job.SetValue(0)
        self.lbl_job.SetLabel(_("Calculating E-field for {}...").format(marker.label))
        self.btn_cancel_job.Enable(True)

    def OnShowTargetSimulation(self, marker, simulation_id):
        record = next(
            (item for item in marker.efield_simulations if item["id"] == simulation_id), None
        )
        if record is None or record.get("status") != "completed":
            return
        if not np.array_equal(marker.coordinate, record["pose"]):
            marker.clear_efield_simulations()
            return
        path = record["filepath"]
        if not os.path.isfile(path):
            wx.MessageBox(
                _("The simulation file is not accessible:\n{}").format(path),
                _("SimNIBS"),
                wx.ICON_WARNING,
            )
            return
        if self._load_efield_result(path):
            self._active_simulation_id = record["id"]
            self._active_target_uuid = marker.marker_uuid

    def _on_target_simulations_removed(self, marker):
        self.execution.queue[:] = [
            run for run in self.execution.queue if run.get("marker") is not marker
        ]
        if marker.marker_uuid == self._active_target_uuid:
            self.OnRemove(None)

    def _on_markers_deleted(self, markers):
        for marker in markers:
            self._on_target_simulations_removed(marker)

    def OnHeadModelDialog(self, evt=None):
        self.charm_dialog.ShowModal()

    def OnOtherPoses(self, evt=None):
        self._refresh_pose_dropdown()
        self.pose_dialog.ShowModal()

    def OnImportModel(self, evt=None):
        path = self._browse_dir(_KEY_M2M_DIR, _("Import an existing m2m model folder"))
        if not path:
            return
        self.txt_m2m.SetValue(path)
        self._m2m_path = path
        self._autofill_sim_output_dir(path)
        for name in ("final_tissues.nii.gz", "final_tissues.nii"):
            labels = os.path.join(path, name)
            if os.path.isfile(labels):
                self._load_tissue_surfaces(labels)
                return
        wx.MessageBox(
            _(
                "Model selected. No final_tissues.nii.gz or final_tissues.nii was found to import tissue surfaces."
            ),
            _("SimNIBS"),
            wx.ICON_INFORMATION,
        )

    def OnCancelJob(self, evt=None):
        if self.execution.running == "charm":
            self.OnCancelCharm(evt)
        else:
            self.OnCancelSimulation(evt)

    def _accept_response(self, request_id, kinds):
        if request_id is None and self.execution.running is not None:
            self._on_error(
                _(
                    "The SimNIBS server does not identify its responses. Update the server before running another job."
                )
            )
            return False
        return self.execution.accepts(request_id, kinds)

    def _on_remote_error(self, message, request_id=None):
        if self._accept_response(request_id, ("charm", "sim", "convert")):
            self._on_error(message)

    def _on_open_nifti(self, filepath, request_id=None):
        if request_id is not None and request_id == self.execution.completed_request_id:
            self.execution.completed_request_id = None
            dialog = dlg.SimnibsImportTissuesDialog(self)
            try:
                if dialog.ShowModal() == wx.ID_YES:
                    self._load_tissue_surfaces(filepath)
            finally:
                dialog.Destroy()

    def _on_close_project(self):
        try:
            if self.execution.running in ("charm", "sim"):
                self.execution.cancel(self.execution.running)
        except ConnectionError:
            log.warning("Could not send cancellation while closing the project")
        finally:
            self.execution.reset()
        self._StopPulse()
        self._matsimnibs = self._latest_matsimnibs = None
        self._m2m_path = None
        self._target_name = ""
        self._sim_output_is_auto = True
        self._pose_markers.clear()
        self._mask_index_by_name.clear()
        self.pose_dialog.combo_poses.SetItems([])
        self.txt_m2m.SetValue("")
        self.txt_sim_out.SetValue("")
        self._show_pose_source()
        self._on_efield_painted([], [])
        self.pose_dialog.btn_run_sim.Enable(False)
        self.btn_cancel_job.Enable(False)
        self.charm_dialog.btn_run_charm.Enable(True)
        self.gauge_job.SetValue(0)
        self.lbl_job.SetLabel(_("Select a head model, coil and target to simulate."))

    def _on_remote_connection(self, connected):
        if not connected and self.execution.running is not None:
            self._StopPulse()
            self.lbl_job.SetLabel(_("Remote connection lost. Waiting for reconnection…"))

    def _start_execution(self, kind, **request):
        try:
            self.execution.start(kind, **request)
        except (RuntimeError, ConnectionError) as exc:
            wx.MessageBox(str(exc), _("SimNIBS"), wx.ICON_WARNING)
            return False
        return True

    def _build_ui(self):
        self.charm_dialog = dlg.SimnibsHeadModelDialog(self)
        self.pose_dialog = dlg.SimnibsCoilPoseDialog(self)
        model_actions = wx.BoxSizer(wx.HORIZONTAL)
        btn_charm = wx.Button(self, label=_("Generate model (CHARM)..."))
        btn_charm.Bind(wx.EVT_BUTTON, self.OnHeadModelDialog)
        btn_import = wx.Button(self, label=_("Import model..."))
        btn_import.Bind(wx.EVT_BUTTON, self.OnImportModel)
        model_actions.Add(btn_charm, 1, wx.RIGHT, 4)
        model_actions.Add(btn_import, 1)

        # TMS SIMULATION
        box_sim = wx.StaticBox(self, -1, _("SimNIBS configuration"))
        sz_sim = wx.StaticBoxSizer(box_sim, wx.VERTICAL)

        self.txt_m2m = wx.TextCtrl(self, -1, "", style=wx.TE_READONLY)
        self.txt_sim_out = wx.TextCtrl(self, -1, "", style=wx.TE_READONLY)
        self.txt_sim_out.SetToolTip(
            _(
                "Filled in automatically next to the m2m folder, as\n"
                "simnibs_simulation_<subjectID>_<coil target>.\n"
                "The target name comes from the navigation target marker, or\n"
                "from the loaded coil pose file when not navigating.\n"
                "Browse to choose a different folder; a folder chosen by hand\n"
                "is kept as is. Created by SimNIBS when the simulation runs."
            )
        )
        self.cmb_coil = wx.ComboBox(self, -1, "", size=wx.Size(120, -1), style=wx.CB_READONLY)
        self._coil_paths: dict[str, str] = {}
        self._populate_coil_models()
        self.txt_didt = wx.TextCtrl(self, -1, "1000000.0")

        btn_m2m = wx.Button(self, -1, _("…"), size=wx.Size(28, -1))
        btn_sim_out = wx.Button(self, -1, _("…"), size=wx.Size(28, -1))
        btn_coil = wx.Button(self, -1, _("Add coil"))

        btn_m2m.Bind(wx.EVT_BUTTON, self.OnBrowseM2M)
        btn_sim_out.Bind(wx.EVT_BUTTON, self.OnBrowseSimOutput)
        btn_coil.Bind(wx.EVT_BUTTON, self.OnAddCoil)
        self.cmb_coil.Bind(wx.EVT_COMBOBOX, self.OnCoilSelected)

        g2 = wx.FlexGridSizer(4, 3, 2, 2)
        g2.AddGrowableCol(1)
        g2.Add(wx.StaticText(self, -1, _("m2m path:")), 0, wx.ALIGN_CENTER_VERTICAL)
        g2.Add(self.txt_m2m, 1, wx.EXPAND)
        g2.Add(btn_m2m, 0)
        g2.Add(wx.StaticText(self, -1, _("Output dir:")), 0, wx.ALIGN_CENTER_VERTICAL)
        g2.Add(self.txt_sim_out, 1, wx.EXPAND)
        g2.Add(btn_sim_out, 0)
        g2.Add(wx.StaticText(self, -1, _("Coil model:")), 0, wx.ALIGN_CENTER_VERTICAL)
        g2.Add(self.cmb_coil, 1, wx.EXPAND)
        g2.Add(btn_coil, 0)
        g2.Add(wx.StaticText(self, -1, _("Default dI/dt (A/s):")), 0, wx.ALIGN_CENTER_VERTICAL)
        g2.Add(self.txt_didt, 1, wx.EXPAND)
        g2.AddSpacer(0)
        sz_sim.Add(g2, 0, wx.EXPAND | wx.ALL, 2)
        reference = wx.StaticText(
            self, label=_("Use the selected model's processed T1.nii.gz as the project image.")
        )
        reference.Wrap(330)
        sz_sim.Add(reference, 0, wx.EXPAND | wx.ALL, 2)

        btn_other_poses = wx.Button(self, label=_("Other coil poses..."))
        btn_other_poses.Bind(wx.EVT_BUTTON, self.OnOtherPoses)
        sz_sim.Add(btn_other_poses, 0, wx.ALL, 2)

        # E-FIELD VISUALIZATION
        box_ef = wx.StaticBox(self, -1, _("E-field Visualization"))
        sz_ef = wx.StaticBoxSizer(box_ef, wx.VERTICAL)

        row_surf = wx.BoxSizer(wx.HORIZONTAL)
        row_surf.Add(
            wx.StaticText(self, -1, _("Surface:")), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4
        )
        self.combo_surface = dlg.CheckCombo(
            self,
            on_change=self.OnSurfaceSelect,
            on_refresh=self._refresh_surface_dropdown,
            empty_label=_("(none — E-field mesh)"),
        )
        self.combo_surface.SetToolTip(
            _(
                "The surfaces the E-field is painted on, in the volume viewer and\n"
                "as a cross section in the axial, coronal and sagittal views.\n"
                "Tick as many as you like; those are the surfaces kept visible.\n"
                "Clearing every tick puts the E-field on a surface of its own.\n"
                "Loading a result with none ticked picks the best surface for you."
            )
        )
        row_surf.Add(self.combo_surface, 1)
        sz_ef.Add(row_surf, 0, wx.EXPAND | wx.ALL, 2)

        row_dist = wx.BoxSizer(wx.HORIZONTAL)
        row_dist.Add(
            wx.StaticText(self, -1, _("Max distance (mm):")),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.spin_distance = wx.SpinCtrlDouble(self, -1, "", size=wx.Size(70, -1), inc=1.0)
        self.spin_distance.SetRange(0.1, 100.0)
        self.spin_distance.SetValue(simnibs_efield.EFIELD_SAMPLING_MAX_DISTANCE)
        self.spin_distance.SetToolTip(
            _(
                "How far a surface point may be from the E-field mesh and still take\n"
                "its value. The result is a grey-matter sheet, so a surface further\n"
                "out shows the field of the tissue underneath it, not its own —\n"
                "raise this only if that is what you want to see.\n"
                "Points beyond the distance are left in their plain colour."
            )
        )
        self.spin_distance.Bind(wx.EVT_SPINCTRLDOUBLE, self.OnMaxDistance)
        self.spin_distance.Bind(wx.EVT_KILL_FOCUS, self.OnMaxDistance)
        row_dist.Add(self.spin_distance, 0)
        sz_ef.Add(row_dist, 0, wx.ALL, 2)

        self.btn_load_efield = wx.Button(self, -1, _("Load E-field result…"))
        self.btn_load_efield.SetToolTip(
            _(
                "Load an E-field surface (.vtk/.vtp) produced by the SimNIBS\n"
                "server and overlay it, coloured by field magnitude, on the 3D view."
            )
        )
        self.btn_load_efield.Bind(wx.EVT_BUTTON, self.OnLoadEfieldResult)
        sz_ef.Add(self.btn_load_efield, 0, wx.ALL, 2)

        self.lbl_efield = wx.StaticText(self, -1, _("No E-field loaded."))
        sz_ef.Add(self.lbl_efield, 0, wx.LEFT | wx.BOTTOM, 2)

        row_cmap = wx.BoxSizer(wx.HORIZONTAL)
        row_cmap.Add(
            wx.StaticText(self, -1, _("Colormap:")), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4
        )
        cmap_choices = [_VTK_COLORMAP] + list(const.MEP_COLORMAP_DEFINITIONS.keys())
        self.combo_cmap = wx.ComboBox(
            self,
            -1,
            size=wx.Size(150, -1),
            choices=cmap_choices,
            style=wx.CB_DROPDOWN | wx.CB_READONLY,
        )
        self.combo_cmap.SetStringSelection(_VTK_COLORMAP)
        self.combo_cmap.SetToolTip(
            _(
                "Colours used for the field magnitude. The first entry is the same "
                "colour series the real-time E-field uses."
            )
        )
        self.combo_cmap.Bind(wx.EVT_COMBOBOX, self.OnColormap)
        row_cmap.Add(self.combo_cmap, 1)
        sz_ef.Add(row_cmap, 0, wx.EXPAND | wx.ALL, 2)

        row_op = wx.BoxSizer(wx.HORIZONTAL)
        row_op.Add(
            wx.StaticText(self, -1, _("E-field opacity:")),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.spin_opacity = wx.SpinCtrlDouble(self, -1, "", size=wx.Size(60, -1), inc=0.05)
        self.spin_opacity.SetRange(0.0, 1.0)
        self.spin_opacity.SetValue(1.0)
        self.spin_opacity.Bind(wx.EVT_TEXT, self.OnOpacity)
        self.spin_opacity.Bind(wx.EVT_SPINCTRL, self.OnOpacity)
        row_op.Add(self.spin_opacity, 0)
        sz_ef.Add(row_op, 0, wx.ALL, 2)

        row_th = wx.BoxSizer(wx.HORIZONTAL)
        row_th.Add(
            wx.StaticText(self, -1, _("Threshold %:")), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4
        )
        self.spin_threshold = wx.SpinCtrlDouble(self, -1, "", size=wx.Size(60, -1), inc=1.0)
        self.spin_threshold.SetRange(0.0, 100.0)
        self.spin_threshold.SetValue(90.0)
        self.spin_threshold.SetToolTip(
            _(
                "Share of the maximum field value above which the area is\n"
                "considered stimulated, as a percentage."
            )
        )
        self.spin_threshold.Bind(wx.EVT_TEXT, self.OnThreshold)
        self.spin_threshold.Bind(wx.EVT_SPINCTRL, self.OnThreshold)
        row_th.Add(self.spin_threshold, 0)
        sz_ef.Add(row_th, 0, wx.ALL, 2)

        self.chk_highlight = wx.CheckBox(self, -1, _("Highlight area above threshold"))
        self.chk_highlight.Bind(wx.EVT_CHECKBOX, self.OnHighlightAboveThreshold)
        sz_ef.Add(self.chk_highlight, 0, wx.ALL, 2)

        self.btn_remove = wx.Button(self, -1, _("Remove E-field"), size=wx.Size(140, -1))
        self.btn_remove.Bind(wx.EVT_BUTTON, self.OnRemove)
        sz_ef.Add(self.btn_remove, 0, wx.ALL, 2)

        self.gauge_job = wx.Gauge(self, range=100)
        self.lbl_job = wx.StaticText(
            self, label=_("Select a coil target and choose E-field from its context menu.")
        )
        self.lbl_job.Wrap(340)
        self.btn_cancel_job = wx.Button(self, label=_("Discard running result"))
        self.btn_cancel_job.Enable(False)
        self.btn_cancel_job.Bind(wx.EVT_BUTTON, self.OnCancelJob)
        self._show_pose_source()

        # outer sizer
        main = wx.BoxSizer(wx.VERTICAL)
        main.Add(model_actions, 0, wx.EXPAND | wx.ALL, 5)
        main.Add(sz_sim, 0, wx.EXPAND | wx.ALL, 5)
        main.Add(self.gauge_job, 0, wx.EXPAND | wx.ALL, 5)
        main.Add(self.lbl_job, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 5)
        main.Add(self.btn_cancel_job, 0, wx.ALL, 5)
        main.Add(sz_ef, 0, wx.EXPAND | wx.ALL, 5)
        self.SetSizer(main)
        self.Layout()

    def _restore_paths(self):
        m2m = self.session.GetConfig(_KEY_M2M_DIR, "")
        self.txt_m2m.SetValue(m2m)
        self.charm_dialog.txt_hm_out.SetValue(self.session.GetConfig(_KEY_SUBJECTS_DIR, ""))
        saved_output = self.session.GetConfig(_KEY_OUTPUT_DIR, "")
        if saved_output:
            self._set_sim_output_dir(saved_output, auto=False)
        else:
            self._autofill_sim_output_dir(m2m)
        saved_coil = self.session.GetConfig(_KEY_COIL_FILE, "")
        if saved_coil:
            self._select_coil_path(saved_coil)
        self.charm_dialog.txt_t1.SetValue(self.session.GetConfig(_KEY_T1_FILE, ""))
        self.charm_dialog.txt_t2.SetValue(self.session.GetConfig(_KEY_T2_FILE, ""))
        if self.session.GetConfig(_KEY_M2M_DIR, ""):
            self.pose_dialog.btn_run_sim.Enable(True)

    def _save_path(self, key, value):
        self.session.SetConfig(key, value)
        Project().simnibs.setdefault("configuration", {})[key] = value
        self.session.ChangeProject()

    def _set_sim_output_dir(self, path: str, auto: bool) -> None:
        """Show `path` as the simulation output folder."""
        self.txt_sim_out.SetValue(path)
        self._sim_output_is_auto = auto
        if path and not auto:
            self._save_path(_KEY_OUTPUT_DIR, path)

    def _autofill_sim_output_dir(self, m2m_path: str | None = None) -> None:
        """Derive the simulation output folder automatically from the m2m path and the coil target."""
        if not self._sim_output_is_auto:
            return
        m2m_path = m2m_path or self.txt_m2m.GetValue().strip()
        if not m2m_path:
            return
        derived = _derive_sim_output_dir(m2m_path, self._target_name, self._coil_name())
        if derived:
            self._set_sim_output_dir(derived, auto=True)

    def _set_target_name(self, name: str) -> None:
        """Name the simulation folder after the coil target `name`."""
        name = _sanitize_for_folder(name or "")
        if name == self._target_name:
            return
        self._target_name = name
        self._autofill_sim_output_dir()

    def _on_set_target(self, marker):
        """A navigation target became active."""
        self._set_target_name(getattr(marker, "label", ""))

    def _on_unset_target(self, marker):
        self._set_target_name("")

    def _browse_file(self, wildcard, session_key, msg=""):
        last = self.session.GetConfig(session_key, "")
        last_dir = os.path.dirname(last) if last else ""
        dialog = wx.FileDialog(
            self,
            message=msg or _("Select file"),
            defaultDir=last_dir,
            defaultFile="",
            wildcard=wildcard,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST | wx.FD_CHANGE_DIR,
        )
        path = None
        try:
            if dialog.ShowModal() == wx.ID_OK:
                path = (
                    dialog.GetPath()
                    if sys.platform == "win32"
                    else dialog.GetPath().encode("utf-8")
                )
        except wx.PyAssertionError:
            if dialog.GetPath():
                path = dialog.GetPath()
        dialog.Destroy()
        if path:
            path = utils.decode(path, const.FS_ENCODE)
            self._save_path(session_key, path)
        return path

    def _browse_dir(self, session_key, msg=""):
        current_dir = os.path.abspath(".")
        last_dir = self.session.GetConfig(session_key, "")
        dialog = wx.DirDialog(
            self,
            message=msg or _("Choose a folder:"),
            defaultPath=last_dir,
            style=wx.DD_DEFAULT_STYLE | wx.DD_DIR_MUST_EXIST | wx.DD_CHANGE_DIR,
        )
        path = None
        try:
            if dialog.ShowModal() == wx.ID_OK:
                path = (
                    dialog.GetPath()
                    if sys.platform == "win32"
                    else dialog.GetPath().encode("utf-8")
                )
        except wx.PyAssertionError:
            if dialog.GetPath():
                path = dialog.GetPath()
        dialog.Destroy()
        os.chdir(current_dir)
        if path:
            path = utils.decode(path, const.FS_ENCODE)
            self._save_path(session_key, path)
        return path

    def OnBrowseT1(self, _evt):
        path = self._browse_file(
            _("NIfTI (*.nii;*.nii.gz)|*.nii;*.nii.gz|All files (*.*)|*.*"),
            _KEY_T1_FILE,
            _("Select T1-weighted image"),
        )
        if path:
            self.charm_dialog.txt_t1.SetValue(path)

    def OnBrowseT2(self, _evt):
        path = self._browse_file(
            _("NIfTI (*.nii;*.nii.gz)|*.nii;*.nii.gz|All files (*.*)|*.*"),
            _KEY_T2_FILE,
            _("Select T2-weighted image"),
        )
        if path:
            self.charm_dialog.txt_t2.SetValue(path)

    def OnBrowseHMOutput(self, _evt):
        path = self._browse_dir(_KEY_SUBJECTS_DIR, _("Choose subjects root folder"))
        if path:
            self.charm_dialog.txt_hm_out.SetValue(path)

    def OnBrowseM2M(self, _evt):
        path = self._browse_dir(_KEY_M2M_DIR, _("Choose m2m_subjectID folder"))
        if path:
            self.txt_m2m.SetValue(path)
            self._m2m_path = path
            self._save_path(_KEY_M2M_DIR, path)
            self._autofill_sim_output_dir(path)
            self.pose_dialog.btn_run_sim.Enable(True)

    def OnBrowseSimOutput(self, _evt):
        path = self._browse_dir(_KEY_OUTPUT_DIR, _("Choose simulation output folder"))
        if path:
            self._set_sim_output_dir(path, auto=False)

    def _populate_coil_models(self):
        sp = _simnibs_site_packages()
        if not sp:
            return
        root = os.path.join(sp, "simnibs", "resources", "coil_models")
        if not os.path.isdir(root):
            return
        found: dict[str, str] = {}
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name.lower().endswith((".ccd", ".tcd")):
                    full = os.path.join(dirpath, name)
                    found[os.path.relpath(full, root)] = full
        for display in sorted(found, key=str.lower):
            self._coil_paths[display] = found[display]
            self.cmb_coil.Append(display)

    def _select_coil_path(self, path):
        target = os.path.normcase(os.path.abspath(path))
        for display, full in self._coil_paths.items():
            if os.path.normcase(os.path.abspath(full)) == target:
                self.cmb_coil.SetValue(display)
                return
        display = _("(added) {}").format(os.path.basename(path))
        self._coil_paths[display] = path
        if self.cmb_coil.FindString(display) == wx.NOT_FOUND:
            self.cmb_coil.Append(display)
        self.cmb_coil.SetValue(display)
        self._autofill_sim_output_dir()

    def _selected_coil_path(self):
        return self._coil_paths.get(self.cmb_coil.GetValue(), "")

    def _coil_name(self) -> str:
        """The coil model the output folder is named after."""
        return _coil_model_name(self._selected_coil_path())

    def OnCoilSelected(self, _evt):
        path = self._selected_coil_path()
        if path:
            self._save_path(_KEY_COIL_FILE, path)
        self._autofill_sim_output_dir()

    def OnAddCoil(self, _evt):
        path = self._browse_file(
            _("SimNIBS coil (*.tcd;*.ccd)|*.tcd;*.ccd|All files (*.*)|*.*"),
            _KEY_COIL_FILE,
            _("Add a SimNIBS coil file"),
        )
        if path:
            self._select_coil_path(path)

    def OnForceQform(self, _evt):
        if self.charm_dialog.chk_force_qform.GetValue():
            self.charm_dialog.chk_force_sform.SetValue(False)

    def OnForceSform(self, _evt):
        if self.charm_dialog.chk_force_sform.GetValue():
            self.charm_dialog.chk_force_qform.SetValue(False)

    def OnRunCharm(self, _evt):
        subject = self.charm_dialog.txt_subject.GetValue().strip()
        t1 = self.charm_dialog.txt_t1.GetValue().strip()
        t2 = self.charm_dialog.txt_t2.GetValue().strip() or None
        outdir = self.charm_dialog.txt_hm_out.GetValue().strip()

        if not subject or not t1 or not outdir:
            wx.MessageBox(
                _("Please fill in Subject ID, T1-weighted image path, and output folder."),
                _("Missing input"),
                wx.ICON_WARNING,
            )
            return

        subject_dir = os.path.join(outdir, f"m2m_{subject}")
        forcerun = self.charm_dialog.chk_forcerun.GetValue()
        force_qform = self.charm_dialog.chk_force_qform.GetValue()
        force_sform = self.charm_dialog.chk_force_sform.GetValue()

        msg = _(
            "charm will create the following folder on the SimNIBS server:\n\n"
            "  {}\n\n"
            "This may take 30–60 minutes and requires several GB of free disk space."
            "{}"
            "{}"
            "\n\nProceed?"
        ).format(
            subject_dir,
            _(
                "\n\nA new sibling folder will be created if the subject folder is not empty. Existing files are preserved."
            )
            if forcerun
            else "",
            _(
                "\n\nNote: --forceqform will be used, which overwrites the sform in the "
                "NIfTI header.\nFor neuronavigation, use the SimNIBS-processed T1.nii.gz "
                "from the m2m folder,\nnot the original input MRI."
            )
            if force_qform
            else "",
        )

        if wx.MessageBox(msg, _("Run SimNIBS charm"), wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
            return

        mri_files = [t1] + ([t2] if t2 else [])
        if not self._start_execution(
            "charm",
            subject_dir=subject_dir,
            mri_files=mri_files,
            forcerun=forcerun,
            force_qform=force_qform,
            force_sform=force_sform,
        ):
            return

        self.charm_dialog.btn_run_charm.Enable(False)
        self.btn_cancel_job.Enable(True)
        self.gauge_job.SetValue(0)
        self.lbl_job.SetLabel(_("Sent to SimNIBS server…"))
        if self.charm_dialog.IsModal():
            self.charm_dialog.EndModal(wx.ID_OK)

    def OnCancelCharm(self, _evt):
        try:
            self.execution.cancel("charm")
        except ConnectionError as exc:
            self._on_error(str(exc))
            return
        self.charm_dialog.btn_run_charm.Enable(True)
        self.btn_cancel_job.Enable(False)
        self.lbl_job.SetLabel(_("Result discarded. The server will finish the current CHARM job."))

    def _on_charm_done(self, m2m_dir, request_id=None):
        if not self._accept_response(request_id, ("charm",)):
            return
        self.execution.finish()
        self.charm_dialog.btn_run_charm.Enable(True)
        self.btn_cancel_job.Enable(False)
        self.gauge_job.SetValue(100)
        self.lbl_job.SetLabel(_("Head model complete."))
        if m2m_dir:
            self._m2m_path = m2m_dir
            self.txt_m2m.SetValue(m2m_dir)
            self._save_path(_KEY_M2M_DIR, m2m_dir)
            self._autofill_sim_output_dir(m2m_dir)
            self.pose_dialog.btn_run_sim.Enable(True)

    def OnLoadTissueSurfaces(self, _evt):
        """
        Browse for a tissue-label NIfTI, then create one
        InVesalius mask per label and generate a VTK surface for each.
        """
        start_dir = self._m2m_path or self.session.GetConfig(_KEY_M2M_DIR, "")
        dlg = wx.FileDialog(
            self,
            message=_("Select tissue-label NIfTI from the m2m folder"),
            defaultDir=start_dir,
            wildcard=_("NIfTI (*.nii;*.nii.gz)|*.nii;*.nii.gz|All files (*.*)|*.*"),
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        )
        if dlg.ShowModal() == wx.ID_OK:
            filepath = utils.decode(dlg.GetPath(), const.FS_ENCODE)
            self._load_tissue_surfaces(filepath)
        dlg.Destroy()

    def _load_tissue_surfaces(self, labels_nii: str) -> None:
        import nibabel as nib

        import invesalius.project as prj
        from invesalius.data.slice_ import Slice
        from invesalius.reader.nifti_utils import validate_mask_compatibility

        try:
            nii = nib.as_closest_canonical(nib.load(labels_nii))
            data = np.asarray(nii.dataobj)
            matrix = Slice().matrix
            if matrix is None:
                raise ValueError(
                    _("Open the model's processed T1.nii.gz before importing tissues.")
                )
            validate_mask_compatibility(data.shape, matrix.shape[::-1])
        except Exception as exc:
            wx.MessageBox(
                _("Could not read NIfTI file:\n{}").format(exc),
                _("SimNIBS"),
                wx.ICON_ERROR,
            )
            return

        present = sorted(int(v) for v in np.unique(data) if v > 0)
        if not present:
            wx.MessageBox(
                _("No tissue labels found in the selected file."), _("SimNIBS"), wx.ICON_WARNING
            )
            return

        info = _label_info(present)
        created: list[tuple[int, str]] = []

        for label in present:
            name, _colour = info[label]
            binary = (data == label).astype(np.uint8) * 255
            mask_img = nib.Nifti1Image(binary, nii.affine, nii.header)

            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as fh:
                tmp = fh.name
            try:
                nib.save(mask_img, tmp)
                proj = prj.Project()
                existing_indexes = set(proj.mask_dict)
                Publisher.sendMessage(
                    "Import Nifti mask", filepath=tmp, mask_name=name, raise_errors=True
                )
                imported = set(proj.mask_dict) - existing_indexes
                if len(imported) != 1:
                    raise ValueError(_("The tissue mask was not imported."))
                idx = imported.pop()
                created.append((idx, name))
            except Exception as exc:
                wx.MessageBox(
                    _("Could not import mask for label {} ({}):\n{}").format(label, name, exc),
                    _("SimNIBS"),
                    wx.ICON_WARNING,
                )
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

        for mask_idx, mask_name in created:
            surface_params = {
                "method": {
                    "algorithm": "ca_smoothing",
                    "options": {
                        "angle": 0.7,
                        "max distance": 3.0,
                        "min weight": 0.5,
                        "steps": 10,
                    },
                },
                "options": {
                    "index": mask_idx,
                    "name": mask_name,
                    "quality": _("Optimal *"),
                    "fill": False,
                    "fill_border_holes": False,
                    "keep_largest": False,
                    "overwrite": False,
                },
            }
            Publisher.sendMessage("Create surface from index", surface_parameters=surface_params)

        self._mask_index_by_name = {name: mask_idx for mask_idx, name in created}
        self._retarget_on_new_surface = self._efield_loaded
        self._refresh_surface_dropdown()

    def _on_coil_pose(self, coord):
        """Store the latest coil pose broadcast by the navigation module."""
        if coord is None or len(coord) < 6:
            return

        try:
            mat = _matsimnibs_from_coord(coord)
        except (TypeError, ValueError):
            return
        if mat is None:
            return

        self._latest_matsimnibs = mat.tolist()

    def _refresh_pose_dropdown(self, _evt=None) -> None:
        """List the coil poses of the marker list, keeping whichever are ticked."""
        self._pose_markers = _coil_markers()
        self.pose_dialog.combo_poses.SetItems(list(self._pose_markers))

    def _checked_poses(self) -> list:
        """The ticked markers, as (display name, marker)."""
        return [
            (name, self._pose_markers[name])
            for name in self.pose_dialog.combo_poses.GetChecked()
            if name in self._pose_markers
        ]

    def OnPoseSelect(self) -> None:
        """The ticked coil markers are the poses to simulate."""
        poses = self._checked_poses()

        if len(poses) == 1:
            name, marker = poses[0]
            try:
                mat = _matsimnibs_from_coord(marker.coordinate)
            except (TypeError, ValueError) as exc:
                wx.MessageBox(str(exc), _("Invalid coil pose"), wx.ICON_WARNING)
                return
            if mat is None:
                self._warn_no_affine()
                return
            self._refresh_mat_display(mat)
            self._set_target_name(marker.label or name)
            self.lbl_job.SetLabel(_("Coil pose from marker {}.").format(name))
        elif poses:
            self.pose_dialog.txt_mat.SetValue(
                _("{} coil poses ticked, simulated one run each:\n{}").format(
                    len(poses), ", ".join(name for name, _marker in poses)
                )
            )
            # Each run names its own folder after its marker.
            self._set_target_name("")
            self.lbl_job.SetLabel(_("{} coil poses to simulate.").format(len(poses)))
        else:
            self._show_pose_source()

    def _show_pose_source(self) -> None:
        """Show the pose a run with no ticked marker would use."""
        if self._matsimnibs is not None:
            self._refresh_mat_display(np.array(self._matsimnibs))
        else:
            self.pose_dialog.txt_mat.SetValue(
                _("No pose — tick a coil marker above, or take one from navigation or a file")
            )

    def _warn_no_affine(self) -> None:
        wx.MessageBox(
            _(
                "The project has no affine matrix, so a coil pose cannot be converted to "
                "SimNIBS coordinates.\n\nOpen the SimNIBS-processed T1.nii.gz from the "
                "m2m folder as the project image."
            ),
            _("SimNIBS"),
            wx.ICON_WARNING,
        )

    def OnLockPose(self, _evt):
        if self._latest_matsimnibs is None:
            wx.MessageBox(
                _("No coil pose received yet.\nThe navigation module must send a coil pose first."),
                _("No pose"),
                wx.ICON_WARNING,
            )
            return
        self._matsimnibs = self._latest_matsimnibs
        self.pose_dialog.combo_poses.SetChecked([])
        self._refresh_mat_display(np.array(self._matsimnibs))

    def _refresh_mat_display(self, mat=None):
        m = mat if mat is not None else np.eye(4)
        lines = [
            f"[ {m[r, 0]:7.3f}  {m[r, 1]:7.3f}  {m[r, 2]:7.3f}  {m[r, 3]:8.2f} ]" for r in range(4)
        ]
        self.pose_dialog.txt_mat.SetValue("\n".join(lines))

    def OnLoadCoilPose(self, _evt):
        path = self._browse_file(
            _("Coil pose matrix (*.txt;*.csv;*.mat)|*.txt;*.csv;*.mat|All files (*.*)|*.*"),
            _KEY_POSE_FILE,
            _("Select a 4x4 coil pose (matsimnibs) matrix"),
        )
        if not path:
            return
        try:
            mat = self._read_matsimnibs(path)
        except Exception as exc:  # noqa: BLE001 - report to the user
            wx.MessageBox(
                _("Could not read a 4x4 coil pose matrix from:\n{}\n\n{}").format(path, exc),
                _("Invalid coil pose"),
                wx.ICON_ERROR,
            )
            return
        self._matsimnibs = mat.tolist()
        self.pose_dialog.combo_poses.SetChecked([])
        self._refresh_mat_display(mat)
        stem = os.path.splitext(os.path.basename(path))[0]
        self._set_target_name(re.sub(r"^(coil_)?pose_", "", stem, flags=re.IGNORECASE))
        self.lbl_job.SetLabel(_("Coil pose loaded from file."))

    @staticmethod
    def _read_matsimnibs(path: str):
        """Read a 4x4 matsimnibs matrix from a whitespace- or comma-delimited text file."""
        try:
            arr = np.loadtxt(path)
        except ValueError:
            arr = np.loadtxt(path, delimiter=",")
        arr = np.asarray(arr, dtype=float)
        if arr.size != 16:
            raise ValueError(_("expected 16 numbers forming a 4x4 matrix, got {}").format(arr.size))
        return _validate_matsimnibs(arr.reshape(4, 4))

    def OnRunSimulation(self, _evt):
        m2m_path = self.txt_m2m.GetValue().strip()
        out_dir = self.txt_sim_out.GetValue().strip()
        coil = self._selected_coil_path().strip()

        try:
            didt = float(self.txt_didt.GetValue())
            if not np.isfinite(didt):
                raise ValueError
        except ValueError:
            wx.MessageBox(_("dI/dt must be a finite number."), _("Input error"), wx.ICON_WARNING)
            return

        if not m2m_path or not out_dir or not coil:
            wx.MessageBox(
                _("Please fill in m2m path, output folder, and coil file."),
                _("Missing input"),
                wx.ICON_WARNING,
            )
            return

        try:
            runs = self._plan_runs(out_dir)
            for run in runs:
                run["matsimnibs"] = _validate_matsimnibs(run["matsimnibs"]).tolist()
        except (TypeError, ValueError) as exc:
            wx.MessageBox(str(exc), _("Invalid coil pose"), wx.ICON_WARNING)
            return
        if not runs:
            return

        overwrite = self.pose_dialog.chk_overwrite.GetValue()
        try:
            self.execution.queue_simulations(
                runs, m2m_dir=m2m_path, coil=coil, didt=didt, overwrite=overwrite
            )
        except (RuntimeError, ConnectionError) as exc:
            wx.MessageBox(str(exc), _("SimNIBS"), wx.ICON_WARNING)
            return
        self._start_next_run()
        if self.pose_dialog.IsModal():
            self.pose_dialog.EndModal(wx.ID_OK)

    def _plan_runs(self, base_out_dir: str) -> list:
        """One entry per coil pose to simulate, each with an output folder of its own."""
        from invesalius.data.markers.marker import MarkerType

        ticked = len(self.pose_dialog.combo_poses.GetChecked())
        self._refresh_pose_dropdown()
        poses = self._checked_poses()
        if len(poses) < ticked:
            wx.MessageBox(
                _("{} of the ticked coil poses are no longer in the marker list.").format(
                    ticked - len(poses)
                ),
                _("SimNIBS"),
                wx.ICON_WARNING,
            )
            if not poses:
                return []

        if poses:
            runs = []
            for name, marker in poses:
                mat = _matsimnibs_from_coord(marker.coordinate)
                if mat is None:
                    self._warn_no_affine()
                    return []
                runs.append(
                    {
                        "name": marker.label or name,
                        "marker_id": marker.marker_id,
                        "marker": marker if marker.marker_type == MarkerType.COIL_TARGET else None,
                        "matsimnibs": mat.tolist(),
                    }
                )
        elif self._matsimnibs is not None:
            runs = [{"name": self._target_name, "marker_id": None, "matsimnibs": self._matsimnibs}]
        else:
            wx.MessageBox(
                _(
                    "No coil pose to simulate.\n\nTick a coil marker, or take a pose from "
                    "navigation or a coil pose file."
                ),
                _("No pose"),
                wx.ICON_WARNING,
            )
            return []

        batch = len(runs) > 1
        assigned: set = set()
        for run in runs:
            path = self._output_dir_for(base_out_dir, run["name"], batch)
            if path in assigned:
                # Two markers whose labels sanitise the same way; their ids do not.
                path = f"{path}_marker{run['marker_id']}"
            assigned.add(path)
            run["output_dir"] = path
        return runs

    def _output_dir_for(self, base: str, target_name: str, batch: bool) -> str:
        """Where one run writes."""
        if self._sim_output_is_auto:
            m2m = self.txt_m2m.GetValue().strip()
            return _derive_sim_output_dir(m2m, target_name, self._coil_name()) or base
        if batch:
            return os.path.join(base, _sanitize_for_folder(target_name) or _SIM_OUT_PREFIX)
        return base

    def _start_next_run(self) -> None:
        """Send the first queued pose to the server."""
        try:
            run = self.execution.start_next()
        except (RuntimeError, ConnectionError) as exc:
            self._on_error(str(exc))
            return
        total = self.execution.run_number + len(self.execution.queue)
        self.pose_dialog.btn_run_sim.Enable(False)
        self.btn_cancel_job.Enable(True)
        self.gauge_job.SetValue(0)
        if total > 1:
            self.lbl_job.SetLabel(
                _("Pose {}/{} ({}) sent to SimNIBS server…").format(
                    self.execution.run_number, total, run["name"] or _("no name")
                )
            )
        else:
            self.lbl_job.SetLabel(_("Sent to SimNIBS server…"))

    def OnCancelSimulation(self, _evt):
        kind = self.execution.running
        if kind not in ("sim", "convert"):
            return
        try:
            pending = self.execution.cancel(kind)
        except ConnectionError as exc:
            self._on_error(str(exc))
            return
        self.pose_dialog.btn_run_sim.Enable(True)
        self.btn_cancel_job.Enable(False)
        self._StopPulse()
        self.lbl_job.SetLabel(
            _(
                "Result discarded; {} queued pose(s) dropped. The server will finish the current job."
            ).format(pending)
            if pending
            else _("Result discarded. The server will finish the current job.")
        )

    def _on_efield_loaded(self, result_msh, request_id=None):
        if not self._accept_response(request_id, ("sim", "convert")):
            return
        target_run = self.execution.target_run
        completed = None
        if target_run is not None:
            valid = result_msh and result_msh.lower().endswith((".vtk", ".vtp"))
            completed = self.execution.complete_target(
                result_msh if valid else None,
                None if valid else _("No E-field surface was returned."),
            )
        converting = self.execution.running == "convert"
        self.execution.finish()
        self._StopPulse()
        if not converting:
            label = os.path.basename(result_msh) if result_msh else _("Simulation complete.")
            self.lbl_job.SetLabel(label)
            self.gauge_job.SetValue(100)
        self.pose_dialog.btn_run_sim.Enable(True)
        self.btn_cancel_job.Enable(False)

        if target_run is not None and completed is None:
            self.lbl_job.SetLabel(_("Result discarded because the coil target changed."))
        elif result_msh and result_msh.lower().endswith((".vtk", ".vtp")):
            self.gauge_job.SetValue(100)
            if self._load_efield_result(result_msh) and completed is not None:
                marker, record = completed
                self._active_simulation_id = record["id"]
                self._active_target_uuid = marker.marker_uuid
        elif result_msh:
            log.warning(
                "SimNIBS returned %s, which is not a surface the viewer can read", result_msh
            )

        if not converting and self.execution.queue:
            self._start_next_run()

    def _OnPulse(self, _evt):
        self.gauge_job.Pulse()

    def _StartPulse(self):
        self._pulse_timer.Start(120)

    def _StopPulse(self):
        if self._pulse_timer.IsRunning():
            self._pulse_timer.Stop()

    def _on_progress(self, message, percent, request_id=None):
        if not self._accept_response(request_id, ("charm", "sim", "convert")):
            return
        if not self._pulse_timer.IsRunning():
            self.gauge_job.SetValue(int(percent or 0))
        self.lbl_job.SetLabel(message)

    def _on_error(self, message):
        self.execution.complete_target(error=message)
        converting = self.execution.running == "convert"
        pending = len(self.execution.queue)
        self.execution.reset()
        self._StopPulse()
        if pending:
            message = _("{}\n\n{} queued coil pose(s) were not simulated.").format(message, pending)
        if converting:
            self.gauge_job.SetValue(0)
            self.lbl_efield.SetLabel(_("Conversion failed."))
        else:
            self.gauge_job.SetValue(0)
            self.lbl_job.SetLabel(f"Error: {message}")
        self.charm_dialog.btn_run_charm.Enable(True)
        self.btn_cancel_job.Enable(False)
        self.pose_dialog.btn_run_sim.Enable(True)
        wx.MessageBox(message, _("SimNIBS error"), wx.ICON_ERROR | wx.OK)

    def OnSurfaceSelect(self) -> None:
        """Show the surfaces just ticked, and paint the E-field on them once there is one."""
        selected = self.combo_surface.GetChecked()
        self._show_masks_for(selected)

        if not self._efield_loaded:
            if selected:
                Publisher.sendMessage(
                    TOPIC_SHOW_SURFACES,
                    index_list=self._surface_indexes(selected),
                    visibility=True,
                )
            return

        try:
            Publisher.sendMessage(
                TOPIC_SET_SURFACES,
                target_surfaces=self._surface_indexes(selected),
                max_distance=self.spin_distance.GetValue(),
            )
        except Exception as exc:  # noqa: BLE001 - report to the user
            log.exception("SimNIBS E-field could not be painted on the chosen surfaces")
            wx.MessageBox(str(exc), _("SimNIBS"), wx.ICON_WARNING)
            # Nothing on screen changed, so put the dropdown back in step with it.
            self.combo_surface.SetChecked(self._efield_targets)

    def OnMaxDistance(self, evt) -> None:
        evt.Skip()
        distance = self.spin_distance.GetValue()
        if not self._efield_loaded or distance == self._painted_distance:
            return
        self._painted_distance = distance
        self.OnSurfaceSelect()

    def _show_masks_for(self, names) -> None:
        """Show the masks of the ticked tissue surfaces, and hide the rest."""
        for name, mask_index in self._mask_index_by_name.items():
            Publisher.sendMessage("Show mask", index=mask_index, value=name in names)
        if len(names) == 1 and names[0] in self._mask_index_by_name:
            Publisher.sendMessage("Change mask selected", index=self._mask_index_by_name[names[0]])

    def _refresh_surface_dropdown(self, _evt=None) -> None:
        """List every surface in the project, keeping whichever are ticked."""
        import invesalius.project as prj

        self.combo_surface.SetItems([str(s.name) for s in prj.Project().surface_dict.values()])

    def _surface_indexes(self, names) -> list:
        import invesalius.project as prj

        wanted = set(names)
        return [
            index
            for index, surface in prj.Project().surface_dict.items()
            if str(surface.name) in wanted
        ]

    def _on_efield_painted(self, painted, refused) -> None:
        if not painted:
            self._active_simulation_id = self._active_target_uuid = None
            self._efield_loaded = False
            self._efield_targets = []
            self._retarget_on_new_surface = False
            self.combo_surface.SetChecked([])
            self.lbl_efield.SetLabel(_("No E-field loaded."))
            return
        self._efield_loaded = True
        self._efield_targets = [name for _index, name, _coverage in painted]

        self._refresh_surface_dropdown()
        if not self.combo_surface.GetChecked():
            self.combo_surface.SetChecked(self._efield_targets)

        visible = set(self.combo_surface.GetChecked()) | set(self._efield_targets)
        Publisher.sendMessage(
            TOPIC_SHOW_SURFACES, index_list=self._surface_indexes(visible), visibility=True
        )

        summary = ", ".join(f"{name} ({coverage:.0%})" for _index, name, coverage in painted)
        if refused:
            skipped = ", ".join(
                name if closest is None else f"{name} {closest:.0f} mm away"
                for name, closest in refused
            )
            summary += _(" — out of reach: {}").format(skipped)
        self.lbl_efield.SetLabel(_("E-field on {}").format(summary))

    def _on_surface_added(self, surface) -> None:
        """A surface finished generating, which happens well after the import is asked for."""
        self._refresh_surface_dropdown()
        if not self._efield_loaded:
            return

        name = str(surface.name)
        if self._retarget_on_new_surface and simnibs_efield.IsDefaultTarget(name):
            self._retarget_on_new_surface = False
            self.combo_surface.SetChecked([name])
            self.OnSurfaceSelect()
        else:
            Publisher.sendMessage(
                TOPIC_SHOW_SURFACES,
                index_list=self._surface_indexes(self._efield_targets),
                visibility=True,
            )

    def OnColormap(self, _evt):
        Publisher.sendMessage(TOPIC_SET_COLORMAP, colormap=self.combo_cmap.GetValue())

    def OnOpacity(self, _evt):
        Publisher.sendMessage(TOPIC_SET_OPACITY, opacity=self.spin_opacity.GetValue())

    def OnThreshold(self, _evt):
        Publisher.sendMessage(TOPIC_SET_THRESHOLD, threshold=self._threshold())

    def OnHighlightAboveThreshold(self, _evt):
        Publisher.sendMessage(TOPIC_SET_HIGHLIGHT, enable=self.chk_highlight.GetValue())

    def _threshold(self):
        return self.spin_threshold.GetValue() / 100.0

    def OnLoadEfieldResult(self, _evt):
        path = self._browse_file(
            _("E-field result (*.vtk;*.vtp;*.msh)|*.vtk;*.vtp;*.msh|All files (*.*)|*.*"),
            _KEY_EFIELD_FILE,
            _("Select an E-field result (.vtk/.vtp or SimNIBS .msh)"),
        )
        if not path:
            return

        if path.lower().endswith(".msh"):
            self._convert_efield_result(path)
        else:
            self._load_efield_result(path)

    def _convert_efield_result(self, filepath: str) -> None:
        if not self._start_execution("convert", result_msh=filepath):
            return
        self._StartPulse()
        self.gauge_job.SetValue(0)
        self.lbl_efield.SetLabel(
            _("Converting {} on the SimNIBS server…").format(os.path.basename(filepath))
        )

    def _load_efield_result(self, filepath: str) -> bool:
        self._refresh_surface_dropdown()
        try:
            Publisher.sendMessage(
                TOPIC_LOAD_RESULT,
                filepath=filepath,
                target_surfaces=self._surface_indexes(self.combo_surface.GetChecked()),
                colormap=self.combo_cmap.GetValue(),
                threshold=self._threshold(),
                opacity=self.spin_opacity.GetValue(),
                max_distance=self.spin_distance.GetValue(),
            )
            self._active_simulation_id = self._active_target_uuid = None
            return True
        except Exception as exc:  # noqa: BLE001 - report to the user
            log.exception("SimNIBS E-field surface could not be loaded")
            wx.MessageBox(
                _("Could not load the E-field surface:\n{}\n\n{}").format(filepath, exc),
                _("SimNIBS"),
                wx.ICON_ERROR,
            )
            return False

    def OnRemove(self, _evt):
        try:
            Publisher.sendMessage(TOPIC_REMOVE_EFIELD)
        finally:
            self._active_simulation_id = self._active_target_uuid = None
            self._efield_loaded = False
            self._efield_targets = []
            self._retarget_on_new_surface = False
            self.combo_surface.SetChecked([])
            self.lbl_efield.SetLabel(_("No E-field loaded."))
