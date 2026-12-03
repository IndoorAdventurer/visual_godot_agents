#include "vga_master_node.h"
#include "vga_profile.h"
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/os.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/display_server.hpp>
#include <godot_cpp/classes/sub_viewport.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/object.hpp>
#include <godot_cpp/variant/typed_array.hpp>

using namespace godot;

VGAMasterNode::VGAMasterNode()
:
    d_env_scene(),
    d_num_envs(2),
    d_obs_res(128, 128),
    d_obs_channels(4),
    d_obs_shader(),
    d_obs_output_size(0),
    d_obs_dispatch_size(0, 0),
    d_ipc_name("vga"),
    d_step_rate_hz(30),
    d_real_time_mode(false),
    d_env_index_offset(0),
    d_total_num_envs(0),
    d_initialized(false)
{}

void VGAMasterNode::_ready() {
    if (Engine::get_singleton()->is_editor_hint())
        return;

    _apply_cmdline_args();

    if (d_env_index_offset < 0 || d_env_index_offset + d_num_envs > get_total_num_envs()) {
        ERR_PRINT("VGAMasterNode: env_index_offset " + itos(d_env_index_offset) +
                  " with num_envs " + itos(d_num_envs) + " exceeds total_num_envs " +
                  itos(get_total_num_envs()) + ". Quitting.");
        get_tree()->quit();
        return;
    }

    _configure_sim_loop();

    // Envs stay out of the tree until IPC init has bound the GPU data buffer,
    // so get_gpu_buffer_rid() is valid inside their _ready().
    std::vector<SubViewport *> subviewports;
    std::vector<VGAAgentNode *> agents;
    if (!_build_envs(&subviewports, &agents)) {
        ERR_PRINT("VGAMasterNode: environment initialization failed. Quitting.");
        _discard_envs(subviewports);
        get_tree()->quit();
        return;
    }

    if (!d_ipc.initialize(d_ipc_name, static_cast<size_t>(d_num_envs), d_obs_res,
                          static_cast<uint32_t>(d_obs_channels), d_obs_shader,
                          static_cast<uint32_t>(d_obs_output_size), d_obs_dispatch_size,
                          agents, subviewports,
                          d_real_time_mode)) {
        ERR_PRINT("VGAMasterNode: IPCController initialization failed. Quitting.");
        _discard_envs(subviewports);
        get_tree()->quit();
        return;
    }

    _attach_envs(subviewports);

    // Flush the render thread so SubViewport framebuffers exist on the GPU
    // before the first fetch_frame call. This force_draw is load-bearing:
    // render_loop_enabled is now false, so without it the first fetch_frame
    // would read an uninitialised framebuffer.
    RenderingServer::get_singleton()->force_draw(false);

    // Blocks until Python has connected and requested its first reset.
    d_ipc.handshake();

    d_initialized = true;
}

void VGAMasterNode::_physics_process(double p_delta) {
    if (Engine::get_singleton()->is_editor_hint() || !d_initialized)
        return;
    VGA_PROFILE_RANGE("VGAMasterNode::_physics_process");

    VGA_PROFILE_PUSH("exchange");
    if (!d_ipc.exchange(p_delta)) {
        ERR_PRINT("VGAMasterNode: exchange failed. Quitting.");
        get_tree()->quit();
    }
    VGA_PROFILE_POP();
}

PackedStringArray VGAMasterNode::_get_configuration_warnings() const {
    PackedStringArray warnings = Node::_get_configuration_warnings();
    if (d_env_scene.is_null())
        warnings.push_back(
            "An environment scene must be provided for the simulation to run.");

    if (d_num_envs <= 0)
        warnings.push_back("Number of environments must be at least 1.");

    if (d_obs_res.x <= 0 or d_obs_res.y < 0)
        warnings.push_back("Observation space resolution must be positive.");

    if (d_obs_shader.is_null() and (d_obs_channels < 1 or d_obs_channels > 4))
        warnings.push_back("Observation channels must be between 1 and 4.");

    if (d_obs_shader.is_valid() and (d_obs_output_size <= 0 or d_obs_output_size % 4 != 0))
        warnings.push_back("Observation output size must be a positive multiple of 4.");

    int max_threads = ProjectSettings::get_singleton()->get_setting(
        "threading/worker_pool/max_threads", -1);
    if (max_threads < 0)
        warnings.push_back(
            "threading/worker_pool/max_threads is at its default of one thread per CPU core. "
            "Its idle threads cost CPU time every step; set it to a small number in "
            "Project Settings (Advanced Settings) and restart the editor.");

    return warnings;
}

void VGAMasterNode::set_env_scene(const Ref<PackedScene> p_scene) {
    d_env_scene = p_scene;
    update_configuration_warnings();
}

Ref<PackedScene> VGAMasterNode::get_env_scene() const {
    return d_env_scene;
}

void VGAMasterNode::set_num_envs(int p_num) {
    d_num_envs = p_num;
    update_configuration_warnings();
}

int VGAMasterNode::get_num_envs() const {
    return d_num_envs;
}

void VGAMasterNode::set_obs_res(Vector2i p_res) {
    d_obs_res = p_res;
    update_configuration_warnings();
}

Vector2i VGAMasterNode::get_obs_res() const {
    return d_obs_res;
}

void VGAMasterNode::set_obs_channels(int p_channels) {
    d_obs_channels = p_channels;
    update_configuration_warnings();
}

int VGAMasterNode::get_obs_channels() const {
    return d_obs_channels;
}

void VGAMasterNode::set_obs_shader(const Ref<RDShaderFile> &p_shader) {
    d_obs_shader = p_shader;
    update_configuration_warnings();
    notify_property_list_changed();
}

Ref<RDShaderFile> VGAMasterNode::get_obs_shader() const {
    return d_obs_shader;
}

void VGAMasterNode::set_obs_output_size(int p_size) {
    d_obs_output_size = p_size;
    update_configuration_warnings();
}

int VGAMasterNode::get_obs_output_size() const {
    return d_obs_output_size;
}

void VGAMasterNode::set_obs_dispatch_size(Vector2i p_size) {
    d_obs_dispatch_size = p_size;
}

Vector2i VGAMasterNode::get_obs_dispatch_size() const {
    return d_obs_dispatch_size;
}

void VGAMasterNode::set_ipc_name(const String &p_name) {
    d_ipc_name = p_name;
}

String VGAMasterNode::get_ipc_name() const {
    return d_ipc_name;
}

void VGAMasterNode::set_step_rate_hz(int p_hz) {
    d_step_rate_hz = p_hz;
}

int VGAMasterNode::get_step_rate_hz() const {
    return d_step_rate_hz;
}

void VGAMasterNode::set_real_time_mode(bool p_enabled) {
    d_real_time_mode = p_enabled;
}

bool VGAMasterNode::get_real_time_mode() const {
    return d_real_time_mode;
}

Dictionary VGAMasterNode::get_user_args() const {
    return d_user_args;
}

int VGAMasterNode::get_env_index_offset() const {
    return d_env_index_offset;
}

int VGAMasterNode::get_total_num_envs() const {
    return d_total_num_envs > 0 ? d_total_num_envs : d_num_envs;
}

// Greys out the observation properties that the obs_shader setting ignores.
void VGAMasterNode::_validate_property(PropertyInfo &p_property) const {
    bool user_shader = d_obs_shader.is_valid();
    if ((p_property.name == StringName("obs_channels") && user_shader) ||
        ((p_property.name == StringName("obs_output_size") ||
          p_property.name == StringName("obs_dispatch_size")) && !user_shader))
        p_property.usage |= PROPERTY_USAGE_READ_ONLY;
}

void VGAMasterNode::_bind_methods() {
    // Environment scene property:
    ClassDB::bind_method(
        D_METHOD("set_env_scene", "p_scene"), &VGAMasterNode::set_env_scene);
    ClassDB::bind_method(
        D_METHOD("get_env_scene"), &VGAMasterNode::get_env_scene);
    ADD_PROPERTY(
        PropertyInfo(
            Variant::OBJECT,
            "environment_scene",
            PROPERTY_HINT_RESOURCE_TYPE, "PackedScene"),
        "set_env_scene",
        "get_env_scene");

    // Number of environments property:
    ClassDB::bind_method(
        D_METHOD("set_num_envs", "p_num"), &VGAMasterNode::set_num_envs);
    ClassDB::bind_method(
        D_METHOD("get_num_envs"), &VGAMasterNode::get_num_envs);
    ADD_PROPERTY(
        PropertyInfo(
            Variant::INT,
            "num_envs",
            PROPERTY_HINT_RANGE, "0,1024,1,or_greater"),
        "set_num_envs",
        "get_num_envs");

    // Screen resolution:
    ClassDB::bind_method(
        D_METHOD("set_obs_res", "p_res"), &VGAMasterNode::set_obs_res);
    ClassDB::bind_method(
        D_METHOD("get_obs_res"), &VGAMasterNode::get_obs_res);
    ADD_PROPERTY(
        PropertyInfo(
            Variant::VECTOR2I, "obs_resolution"),
            "set_obs_res", "get_obs_res");

    // Observation channels:
    ClassDB::bind_method(
        D_METHOD("set_obs_channels", "p_channels"), &VGAMasterNode::set_obs_channels);
    ClassDB::bind_method(
        D_METHOD("get_obs_channels"), &VGAMasterNode::get_obs_channels);
    ADD_PROPERTY(
        PropertyInfo(Variant::INT, "obs_channels", PROPERTY_HINT_RANGE, "1,4,1"),
        "set_obs_channels", "get_obs_channels");

    // User packing shader:
    ClassDB::bind_method(
        D_METHOD("set_obs_shader", "p_shader"), &VGAMasterNode::set_obs_shader);
    ClassDB::bind_method(
        D_METHOD("get_obs_shader"), &VGAMasterNode::get_obs_shader);
    ADD_PROPERTY(
        PropertyInfo(Variant::OBJECT, "obs_shader",
                     PROPERTY_HINT_RESOURCE_TYPE, "RDShaderFile"),
        "set_obs_shader", "get_obs_shader");
    ClassDB::bind_method(
        D_METHOD("set_obs_output_size", "p_size"), &VGAMasterNode::set_obs_output_size);
    ClassDB::bind_method(
        D_METHOD("get_obs_output_size"), &VGAMasterNode::get_obs_output_size);
    ADD_PROPERTY(
        PropertyInfo(Variant::INT, "obs_output_size", PROPERTY_HINT_RANGE,
                     "0,1048576,4,or_greater,suffix:B"),
        "set_obs_output_size", "get_obs_output_size");
    ClassDB::bind_method(
        D_METHOD("set_obs_dispatch_size", "p_size"), &VGAMasterNode::set_obs_dispatch_size);
    ClassDB::bind_method(
        D_METHOD("get_obs_dispatch_size"), &VGAMasterNode::get_obs_dispatch_size);
    ADD_PROPERTY(
        PropertyInfo(Variant::VECTOR2I, "obs_dispatch_size"),
        "set_obs_dispatch_size", "get_obs_dispatch_size");

    // IPC name:
    ClassDB::bind_method(
        D_METHOD("set_ipc_name", "p_name"), &VGAMasterNode::set_ipc_name);
    ClassDB::bind_method(
        D_METHOD("get_ipc_name"), &VGAMasterNode::get_ipc_name);
    ADD_PROPERTY(
        PropertyInfo(Variant::STRING, "ipc_name"),
        "set_ipc_name", "get_ipc_name");

    // User-defined cmdline args (everything after -- not consumed by VGAMasterNode):
    ClassDB::bind_method(
        D_METHOD("get_user_args"), &VGAMasterNode::get_user_args);

    // Placement among all Godot processes of a run (cmdline only):
    ClassDB::bind_method(
        D_METHOD("get_env_index_offset"), &VGAMasterNode::get_env_index_offset);
    ClassDB::bind_method(
        D_METHOD("get_total_num_envs"), &VGAMasterNode::get_total_num_envs);

    // Step rate:
    ClassDB::bind_method(
        D_METHOD("set_step_rate_hz", "p_hz"), &VGAMasterNode::set_step_rate_hz);
    ClassDB::bind_method(
        D_METHOD("get_step_rate_hz"), &VGAMasterNode::get_step_rate_hz);
    ADD_PROPERTY(
        PropertyInfo(Variant::INT, "step_rate_hz", PROPERTY_HINT_RANGE, "1,1000,1,or_greater"),
        "set_step_rate_hz", "get_step_rate_hz");

    // Real-time mode:
    ClassDB::bind_method(
        D_METHOD("set_real_time_mode", "p_enabled"), &VGAMasterNode::set_real_time_mode);
    ClassDB::bind_method(
        D_METHOD("get_real_time_mode"), &VGAMasterNode::get_real_time_mode);
    ADD_PROPERTY(
        PropertyInfo(Variant::BOOL, "real_time_mode"),
        "set_real_time_mode", "get_real_time_mode");
}

void VGAMasterNode::_apply_cmdline_args() {
    PackedStringArray args = OS::get_singleton()->get_cmdline_user_args();
    for (int i = 0; i < args.size(); ++i) {
        const String &arg = args[i];
        int eq = arg.find("=");
        if (eq == -1)
            continue;
        String key = arg.substr(0, eq);
        String val = arg.substr(eq + 1);

        if      (key == "ipc_name")             d_ipc_name            = val;
        else if (key == "num_envs")             d_num_envs            = val.to_int();
        else if (key == "obs_width")            d_obs_res.x           = val.to_int();
        else if (key == "obs_height")           d_obs_res.y           = val.to_int();
        else if (key == "obs_channels")         d_obs_channels        = val.to_int();
        else if (key == "obs_output_size")      d_obs_output_size     = val.to_int();
        else if (key == "obs_dispatch_width")   d_obs_dispatch_size.x = val.to_int();
        else if (key == "obs_dispatch_height")  d_obs_dispatch_size.y = val.to_int();
        else if (key == "step_rate_hz")         d_step_rate_hz        = val.to_int();
        else if (key == "real_time_mode")       d_real_time_mode      = val.to_int() != 0;
        else if (key == "env_index_offset")     d_env_index_offset    = val.to_int();
        else if (key == "total_num_envs")       d_total_num_envs      = val.to_int();
        else                                    d_user_args[key]      = val;
    }
}

void VGAMasterNode::_configure_sim_loop() {
    Engine *engine = Engine::get_singleton();
    // Physics step must be much smaller than one main-loop iteration so the
    // accumulator fires on every iteration. time_scale keeps the reported delta at 1/step_rate_hz.
    engine->set_physics_ticks_per_second(static_cast<int>(SIM_TIME_MULTIPLIER) * d_step_rate_hz);
    // With time_scale this large, wall_delta * time_scale always exceeds one physics step,
    // so the per-frame physics cap always bites and exactly one tick fires per iteration.
    engine->set_time_scale(SIM_TIME_MULTIPLIER);
    engine->set_max_physics_steps_per_frame(1);
    engine->set_physics_jitter_fix(0.0);
    // One main-loop iteration is exactly one tick, so the frame limiter is a step
    // limiter: capping it at step_rate_hz paces the simulation to the wall clock.
    engine->set_max_fps(d_real_time_mode ? d_step_rate_hz : 0);

    // Belt-and-braces: assert the default; a project setting could override it.
    ERR_FAIL_COND_MSG(
        OS::get_singleton()->is_in_low_processor_usage_mode(),
        "VGAMasterNode: low_processor_usage_mode is enabled — this would sleep between "
        "iterations and break the sim-loop. Disable it in Project Settings.");

    // Vsync also off in realtime mode. Else it would fight max_fps over pacing.
    DisplayServer::get_singleton()->window_set_vsync_mode(DisplayServer::VSYNC_DISABLED);
    // Shrink the main window to the minimum — output goes to SubViewports, not here.
    // Real-time mode keeps the project's configured window size so it can be watched.
    if (!d_real_time_mode)
        DisplayServer::get_singleton()->window_set_size(Vector2i(1, 1));
    get_tree()->set_physics_interpolation_enabled(false);
    // Kill the automatic render loop; we drive rendering manually via force_draw().
    RenderingServer::get_singleton()->set_render_loop_enabled(false);
}

bool VGAMasterNode::_build_envs(std::vector<SubViewport *> *r_viewports,
                                std::vector<VGAAgentNode *> *r_agents) {
    if (d_env_scene.is_null())
        return false;

    r_viewports->reserve(d_num_envs);
    r_agents->reserve(d_num_envs);
    for (int idx = 0; idx != d_num_envs; ++idx) {
        // Create subviewport:
        SubViewport *subview = memnew(SubViewport);
        subview->set_size(d_obs_res);
        subview->set_update_mode(SubViewport::UPDATE_ALWAYS);
        subview->set_use_own_world_3d(true);

        // Instantiate simulation scene:
        Node *scene_inst = d_env_scene->instantiate();

        TypedArray<Node> found = scene_inst->find_children("*", "VGAAgentNode", true, false);
        VGAAgentNode *agent = found.is_empty()
                                ? nullptr
                                : Object::cast_to<VGAAgentNode>(found[0]);
        if (!agent) {
            ERR_PRINT("VGAMasterNode: no VGAAgentNode found in environment scene.");
            memdelete(scene_inst);
            memdelete(subview);
            return false;
        }
        // Before the scene enters the tree, so both indices are already
        // valid inside the environment's own _ready().
        agent->set_env_indices(static_cast<int64_t>(idx),
                               static_cast<int64_t>(d_env_index_offset + idx));

        subview->add_child(scene_inst);

        r_viewports->push_back(subview);
        r_agents->push_back(agent);
    }
    return true;
}

void VGAMasterNode::_attach_envs(const std::vector<SubViewport *> &viewports) {
    for (SubViewport *subview : viewports)
        add_child(subview);
}

void VGAMasterNode::_discard_envs(const std::vector<SubViewport *> &viewports) {
    for (SubViewport *subview : viewports)
        memdelete(subview);
}
