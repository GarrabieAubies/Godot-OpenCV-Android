extends Label

var _frame := 0

func _ready():
    text = "ready os=" + OS.get_name()

func _process(_delta):
    _frame += 1
    var feeds := CameraServer.get_feed_count()
    var perms := OS.get_granted_permissions()
    var has_cam := "android.permission.CAMERA" in perms or "CAMERA" in perms
    text = "f=%d ext=%s feeds=%d cam_perm=%s" % [
        _frame,
        str(ClassDB.class_exists("CVCamera")),
        feeds,
        str(has_cam)
    ]
