extends Node

var camera
@export_group("Canvas")
@export var camera_canvas : Sprite2D
@export var overlay_canvas : Sprite2D
@export_group("Input")
@export var threshold_slider : Range
@export var mode_button : OptionButton
@export var overlay_button : CheckButton
@export_group("Label")
@export var rectangle_label : Label
@export var debug_label : Label
var texture : ImageTexture
var overlay_texture : ImageTexture

var _camera_opened := false
var _frame_count := 0
var _perm_granted_time := -1.0  # seconds since start when permission was first seen
var _camera_open_attempts := 0

func _ready():
    texture = ImageTexture.new()
    overlay_texture = ImageTexture.new()
    threshold_slider.value_changed.connect(_on_threshold_changed)

    if ClassDB.class_exists("CVCamera"):
        camera = ClassDB.instantiate("CVCamera")
        debug_label.text = "CVCamera OK - os=" + OS.get_name()
    else:
        debug_label.text = "CVCamera MISSING - extension not loaded!"
        return

    if OS.get_name() == "Android":
        OS.request_permission("CAMERA")
    else:
        camera.open(0, 1920, 1080)
        camera.flip(false, false)
        _camera_opened = true

func _process(_delta):
    _frame_count += 1
    # Always write to debug_label so we know _process is running
    debug_label.text = "frame=%d os=%s opened=%s" % [_frame_count, OS.get_name(), str(_camera_opened)]

    if OS.get_name() == "Android" and not _camera_opened:
        var perms : PackedStringArray = OS.get_granted_permissions()
        var has_cam := "android.permission.CAMERA" in perms or "CAMERA" in perms
        if not has_cam:
            debug_label.text = "f=%d waiting cam perm" % _frame_count
            return

        # Record when permission was first observed
        if _perm_granted_time < 0.0:
            _perm_granted_time = Time.get_ticks_msec() / 1000.0

        var elapsed := Time.get_ticks_msec() / 1000.0 - _perm_granted_time

        # Wait 1s after grant for the camera service to propagate the permission
        if elapsed < 1.0:
            debug_label.text = "f=%d perm OK, wait %.1fs" % [_frame_count, elapsed]
            return

        # Attempt to open (retry every 1s, up to 5 times)
        if elapsed - _camera_open_attempts >= 1.0:
            _camera_open_attempts += 1
            camera.open(0, 1280, 720)
            debug_label.text = "f=%d open attempt %d w=%d" % [_frame_count, _camera_open_attempts, camera.get_width()]
            if camera.get_width() > 0:
                _camera_opened = true
            elif _camera_open_attempts >= 5:
                debug_label.text = "f=%d CAMERA FAILED after 5 attempts" % _frame_count
                _camera_opened = true  # stop retrying
        else:
            debug_label.text = "f=%d attempt %d failed, retrying..." % [_frame_count, _camera_open_attempts]
        return

    if OS.get_name() == "Android":
        debug_label.text = "f=%d w=%d h=%d" % [_frame_count, camera.get_width(), camera.get_height()]

    var img_color : Image = camera.get_image()
    var img_thresh : Image = camera.get_threshold_image()

    match mode_button.selected:
        0: # Color
            if img_color: texture.set_image(img_color)
        1: # Grey
            var img_gray : Image = camera.get_gray_image()
            if img_gray: texture.set_image(img_gray)
        2: # Threshold
            if img_thresh: texture.set_image(img_thresh)

    rectangle_label.text = str(camera.find_rectangles(overlay_button.button_pressed))

    if overlay_button.button_pressed:
        var img_overlay : Image = camera.get_overlay_image()
        if img_overlay: overlay_texture.set_image(img_overlay)
    overlay_canvas.visible = overlay_button.button_pressed

    camera_canvas.texture = texture
    overlay_canvas.texture = overlay_texture


func _on_threshold_changed(value : float):
    camera.set_threshold(value)
