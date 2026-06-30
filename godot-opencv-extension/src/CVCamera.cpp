#include "CVCamera.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio/registry.hpp>
#include <godot_cpp/variant/utility_functions.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <bitset>
#ifdef ANDROID_ENABLED
#include <android/looper.h>
#include <camera/NdkCameraManager.h>
#include <camera/NdkCameraError.h>
#include <camera/NdkCameraDevice.h>
#include <camera/NdkCaptureRequest.h>
#include <camera/NdkCameraCaptureSession.h>
#include <media/NdkImageReader.h>
#include <atomic>
#endif

using namespace godot;

// ============================================================
// Android direct Camera2 NDK implementation
// Bypasses cv::VideoCapture whose backend fails in GDExtension context
// ============================================================
#ifdef ANDROID_ENABLED

struct AndroidCam {
    ACameraManager*                 manager      = nullptr;
    ACameraDevice*                  device       = nullptr;
    AImageReader*                   reader       = nullptr;
    ANativeWindow*                  window       = nullptr;
    ACaptureSessionOutputContainer* outContainer = nullptr;
    ACaptureSessionOutput*          sessionOut   = nullptr;
    ACameraOutputTarget*            outTarget    = nullptr;
    ACameraCaptureSession*          session      = nullptr;
    ACaptureRequest*                request      = nullptr;
    std::atomic<bool>               ready        {false};
};

static void cam_onDisconnected(void*, ACameraDevice*) {}
static void cam_onError(void* ctx, ACameraDevice*, int err) {
    UtilityFunctions::print(String("AndroidCam: device error ") + String::num_int64(err));
}
static void cam_onSessionClosed(void*, ACameraCaptureSession*) {}
static void cam_onSessionReady(void* ctx, ACameraCaptureSession*) {
    static_cast<AndroidCam*>(ctx)->ready.store(true);
}
static void cam_onSessionActive(void* ctx, ACameraCaptureSession*) {
    static_cast<AndroidCam*>(ctx)->ready.store(true); // treat active as ready too
}

// Convert AImage (YUV_420_888) → BGR cv::Mat
static void aimage_to_bgr(AImage* img, cv::Mat& out) {
    int32_t w = 0, h = 0;
    AImage_getWidth(img, &w);
    AImage_getHeight(img, &h);
    if (w <= 0 || h <= 0) return;

    uint8_t *yData = nullptr, *uData = nullptr, *vData = nullptr;
    int yLen = 0, uLen = 0, vLen = 0;
    int32_t yStride = 0, uvStride = 0, uvPixelStride = 0;

    AImage_getPlaneData(img, 0, &yData, &yLen);
    AImage_getPlaneRowStride(img, 0, &yStride);
    AImage_getPlaneData(img, 1, &uData, &uLen);
    AImage_getPlaneRowStride(img, 1, &uvStride);
    AImage_getPlanePixelStride(img, 1, &uvPixelStride);
    AImage_getPlaneData(img, 2, &vData, &vLen);

    cv::Mat yuv(h * 3 / 2, w, CV_8UC1);

    // Y plane — copy row by row to skip stride padding
    for (int row = 0; row < h; ++row)
        memcpy(yuv.data + row * w, yData + row * yStride, w);

    uint8_t* chromaDst = yuv.data + h * w;

    if (uvPixelStride == 2) {
        // Interleaved: NV21 (VU) or NV12 (UV) — detect by pointer order
        bool isNV21 = (vData < uData);
        uint8_t* chromaSrc = isNV21 ? vData : uData;
        for (int row = 0; row < h / 2; ++row)
            memcpy(chromaDst + row * w, chromaSrc + row * uvStride, w);
        cv::cvtColor(yuv, out, isNV21 ? cv::COLOR_YUV2BGR_NV21 : cv::COLOR_YUV2BGR_NV12);
    } else {
        // Planar I420: U plane then V plane
        for (int row = 0; row < h / 2; ++row)
            memcpy(chromaDst + row * (w / 2), uData + row * uvStride, w / 2);
        chromaDst += (h / 2) * (w / 2);
        for (int row = 0; row < h / 2; ++row)
            memcpy(chromaDst + row * (w / 2), vData + row * uvStride, w / 2);
        cv::cvtColor(yuv, out, cv::COLOR_YUV2BGR_I420);
    }
}

#endif // ANDROID_ENABLED

typedef cv::Vec<uint8_t, 4> Pixel;

void CVCamera::_bind_methods()
{
    ClassDB::bind_method(D_METHOD("_to_string"), &CVCamera::_to_string);
    ClassDB::bind_method(D_METHOD("open"), &CVCamera::open);
    ClassDB::bind_method(D_METHOD("open_file"), &CVCamera::open_file);
    ClassDB::bind_method(D_METHOD("close"), &CVCamera::close);
    ClassDB::bind_method(D_METHOD("get_image"), &CVCamera::get_image);
    ClassDB::bind_method(D_METHOD("get_gray_image"), &CVCamera::get_gray_image);
    ClassDB::bind_method(D_METHOD("get_overlay_image"), &CVCamera::get_overlay_image);
    ClassDB::bind_method(D_METHOD("get_width"), &CVCamera::get_width);
    ClassDB::bind_method(D_METHOD("get_height"), &CVCamera::get_height);
    ClassDB::bind_method(D_METHOD("flip"), &CVCamera::flip);
    ClassDB::bind_method(D_METHOD("set_threshold"), &CVCamera::set_threshold);
    ClassDB::bind_method(D_METHOD("get_threshold_image"), &CVCamera::get_threshold_image);

    ClassDB::bind_method(D_METHOD("find_rectangles"), &CVCamera::find_rectangles);
    ClassDB::bind_method(D_METHOD("process_image", "image"), &CVCamera::process_image);
}

CVCamera::CVCamera()
{
    last_update_frame = -1;
    threshold = 0.0;
#ifdef ANDROID_ENABLED
    m_androidCam = nullptr;
#endif
}

CVCamera::~CVCamera()
{
    close();
}

void CVCamera::process_image(Ref<Image> image)
{
    if (image.is_null() || image->is_empty())
        return;

    PackedByteArray data = image->get_data();
    int w = image->get_width();
    int h = image->get_height();

    // Godot images from CameraServer are RGB8; convert to the internal BGR layout.
    cv::Mat input(h, w, CV_8UC3, (void *)data.ptr());
    cv::cvtColor(input, frame_rgb, cv::COLOR_RGB2BGR);
    frame_raw = frame_rgb.clone();
    cv::cvtColor(frame_rgb, frame_gray, cv::COLOR_BGR2GRAY);
    frame_overlay = cv::Mat::zeros(frame_raw.size(), CV_8UC4);

    // Mark as up-to-date for this engine frame so update_frame() won't overwrite it.
    last_update_frame = Engine::get_singleton()->get_process_frames();
}

void CVCamera::open(int device, int width = 1920, int height = 1080)
{
#ifdef ANDROID_ENABLED
    close(); // release any previously opened camera

    if (ALooper_forThread() == nullptr)
        ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);

    AndroidCam* cam = new AndroidCam();

    cam->manager = ACameraManager_create();
    if (!cam->manager) {
        UtilityFunctions::push_error("AndroidCam: ACameraManager_create failed");
        delete cam; return;
    }

    ACameraIdList* ids = nullptr;
    if (ACameraManager_getCameraIdList(cam->manager, &ids) != ACAMERA_OK || !ids) {
        UtilityFunctions::push_error("AndroidCam: getCameraIdList failed");
        ACameraManager_delete(cam->manager); delete cam; return;
    }
    UtilityFunctions::print(String("AndroidCam: ") + String::num_int64(ids->numCameras) + " cameras found");

    if (ids->numCameras <= device) {
        UtilityFunctions::push_error("AndroidCam: camera index out of range");
        ACameraManager_deleteCameraIdList(ids);
        ACameraManager_delete(cam->manager); delete cam; return;
    }

    // Open device (synchronous: device pointer is valid on ACAMERA_OK return)
    ACameraDevice_StateCallbacks devCb = { cam, cam_onDisconnected, cam_onError };
    camera_status_t st = ACameraManager_openCamera(cam->manager, ids->cameraIds[device], &devCb, &cam->device);
    ACameraManager_deleteCameraIdList(ids);

    if (st != ACAMERA_OK || !cam->device) {
        UtilityFunctions::push_error(String("AndroidCam: openCamera st=") + String::num_int64((int)st));
        ACameraManager_delete(cam->manager); delete cam; return;
    }
    UtilityFunctions::print("AndroidCam: device opened");

    // Image reader — YUV_420_888, 2 buffers
    media_status_t mst = AImageReader_new(width, height, AIMAGE_FORMAT_YUV_420_888, 2, &cam->reader);
    if (mst != AMEDIA_OK) {
        UtilityFunctions::push_error(String("AndroidCam: AImageReader_new mst=") + String::num_int64((int)mst));
        ACameraDevice_close(cam->device);
        ACameraManager_delete(cam->manager); delete cam; return;
    }
    AImageReader_getWindow(cam->reader, &cam->window);

    // Capture session
    ACaptureSessionOutputContainer_create(&cam->outContainer);
    ACaptureSessionOutput_create(cam->window, &cam->sessionOut);
    ACaptureSessionOutputContainer_add(cam->outContainer, cam->sessionOut);

    ACameraCaptureSession_stateCallbacks sessionCb = {
        cam, cam_onSessionClosed, cam_onSessionReady, cam_onSessionActive
    };
    st = ACameraDevice_createCaptureSession(cam->device, cam->outContainer, &sessionCb, &cam->session);
    if (st != ACAMERA_OK) {
        UtilityFunctions::push_error(String("AndroidCam: createCaptureSession st=") + String::num_int64((int)st));
        AImageReader_delete(cam->reader);
        ACameraDevice_close(cam->device);
        ACameraManager_delete(cam->manager); delete cam; return;
    }

    // Give the session up to 1s to fire onReady/onActive via ALooper.
    // On some devices/threads the callback is never delivered here — we proceed regardless.
    for (int ms = 0; ms < 1000 && !cam->ready; ms += 10)
        ALooper_pollAll(10, nullptr, nullptr, nullptr);
    UtilityFunctions::print(String("AndroidCam: session callback fired=") + (cam->ready ? "yes" : "no, proceeding anyway"));

    // Start repeating preview capture (works even before onReady on most devices)
    ACameraDevice_createCaptureRequest(cam->device, TEMPLATE_PREVIEW, &cam->request);
    ACameraOutputTarget_create(cam->window, &cam->outTarget);
    ACaptureRequest_addTarget(cam->request, cam->outTarget);
    camera_status_t reqSt = ACameraCaptureSession_setRepeatingRequest(cam->session, nullptr, 1, &cam->request, nullptr);
    UtilityFunctions::print(String("AndroidCam: setRepeatingRequest st=") + String::num_int64((int)reqSt));
    if (reqSt != ACAMERA_OK) {
        UtilityFunctions::push_error("AndroidCam: setRepeatingRequest failed");
        ACameraCaptureSession_close(cam->session);
        AImageReader_delete(cam->reader);
        ACameraDevice_close(cam->device);
        ACameraManager_delete(cam->manager); delete cam; return;
    }

    // Wait for first actual frame — the real proof the camera is capturing
    bool gotFrame = false;
    for (int ms = 0; ms < 5000 && !gotFrame; ms += 10) {
        ALooper_pollAll(10, nullptr, nullptr, nullptr);
        AImage* img = nullptr;
        if (AImageReader_acquireLatestImage(cam->reader, &img) == AMEDIA_OK && img) {
            AImage_delete(img);
            gotFrame = true;
        }
    }
    if (!gotFrame) {
        UtilityFunctions::push_error("AndroidCam: no frame in 5s");
        ACameraCaptureSession_close(cam->session);
        AImageReader_delete(cam->reader);
        ACameraDevice_close(cam->device);
        ACameraManager_delete(cam->manager); delete cam; return;
    }
    UtilityFunctions::print(String("AndroidCam: first frame OK — capturing ") + String::num_int64(width) + "x" + String::num_int64(height));

    m_androidCam = cam;
    return;
#endif

    // Desktop path
    bool ok = capture.open(device);
    if (!ok || !capture.isOpened()) {
        capture.release();
        UtilityFunctions::push_error("Couldn't open camera device " + String::num_int64(device));
        return;
    }
    capture.set(cv::CAP_PROP_FRAME_WIDTH, width);
    capture.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    UtilityFunctions::print("Camera opened: "
        + String::num_int64((int64_t)capture.get(cv::CAP_PROP_FRAME_WIDTH))
        + "x" + String::num_int64((int64_t)capture.get(cv::CAP_PROP_FRAME_HEIGHT)));
}

void CVCamera::open_file(String path)
{
    const cv::String pathStr(path.utf8());
    capture.open(pathStr);
    if (!capture.isOpened())
    {
        capture.release();
        UtilityFunctions::push_error("Couldn't open camera.");
    }
}

void CVCamera::close()
{
#ifdef ANDROID_ENABLED
    if (m_androidCam) {
        if (m_androidCam->session)      ACameraCaptureSession_close(m_androidCam->session);
        if (m_androidCam->request)      ACaptureRequest_free(m_androidCam->request);
        if (m_androidCam->outTarget)    ACameraOutputTarget_free(m_androidCam->outTarget);
        if (m_androidCam->sessionOut)   ACaptureSessionOutput_free(m_androidCam->sessionOut);
        if (m_androidCam->outContainer) ACaptureSessionOutputContainer_free(m_androidCam->outContainer);
        if (m_androidCam->reader)       AImageReader_delete(m_androidCam->reader);
        if (m_androidCam->device)       ACameraDevice_close(m_androidCam->device);
        if (m_androidCam->manager)      ACameraManager_delete(m_androidCam->manager);
        delete m_androidCam;
        m_androidCam = nullptr;
    }
    return;
#endif
    capture.release();
}

void CVCamera::update_frame()
{
    // Only update the frame once per godot process frame
    uint64_t current_frame = Engine::get_singleton()->get_process_frames();
    if (current_frame == last_update_frame)
    {
        return;
    }
    last_update_frame = current_frame;

#ifdef ANDROID_ENABLED
    if (m_androidCam && m_androidCam->reader) {
        AImage* img = nullptr;
        if (AImageReader_acquireLatestImage(m_androidCam->reader, &img) == AMEDIA_OK && img) {
            aimage_to_bgr(img, frame_raw);
            AImage_delete(img);
        }
    }
#else
    capture.read(frame_raw);
#endif

    if (frame_raw.empty())
    {
        return;
    }

    if (flip_lr || flip_ud)
    {
        int code = flip_lr ? (flip_ud ? -1 : 1) : 0;
        cv::flip(frame_raw, frame_raw, code);
    }

    cv::cvtColor(frame_raw, frame_rgb, cv::COLOR_BGR2RGB);
    cv::cvtColor(frame_rgb, frame_gray, cv::COLOR_RGB2GRAY);
    frame_overlay = cv::Mat::zeros(frame_raw.size(), CV_8UC4);
    cv::cvtColor(frame_overlay, frame_overlay, cv::COLOR_BGRA2RGBA);
}

Ref<Image> CVCamera::mat_to_image(cv::Mat mat)
{
    cv::Mat image_mat;
    if (mat.channels() == 1)
    {
        cv::cvtColor(mat, image_mat, cv::COLOR_GRAY2RGB);
    }
    else if (mat.channels() == 4)
    {
        // Turn Pixels alpha value opaque, where there is anything but black
        image_mat = mat;
        image_mat.forEach<Pixel>([](Pixel &p, const int *position) -> void
                                 {
            if (p[0] > 0 || p[1] > 0 || p[2] > 0)
            {
                p[3] = 255;
            } });
    }
    else
    {
        image_mat = mat;
    }

    int sizear = image_mat.cols * image_mat.rows * image_mat.channels();

    PackedByteArray bytes;
    bytes.resize(sizear);
    memcpy(bytes.ptrw(), image_mat.data, sizear);

    Ref<Image> image;
    if (image_mat.channels() == 4)
    {
        image = Image::create_from_data(image_mat.cols, image_mat.rows, false, Image::Format::FORMAT_RGBA8, bytes);
    }
    else
    {
        image = Image::create_from_data(image_mat.cols, image_mat.rows, false, Image::Format::FORMAT_RGB8, bytes);
    }
    return image;
}

Ref<Image> CVCamera::get_image()
{
    update_frame();
    if (frame_rgb.empty()) return Ref<Image>();
    return mat_to_image(frame_rgb);
}

Ref<Image> CVCamera::get_gray_image()
{
    update_frame();
    if (frame_gray.empty()) return Ref<Image>();
    return mat_to_image(frame_gray);
}

Ref<Image> CVCamera::get_overlay_image()
{
    update_frame();
    if (frame_overlay.empty()) return Ref<Image>();
    return mat_to_image(frame_overlay);
}

int CVCamera::get_width()
{
    return frame_raw.cols;
}

int CVCamera::get_height()
{
    return frame_raw.rows;
}

void CVCamera::flip(bool flip_lr, bool flip_ud)
{
    this->flip_lr = flip_lr;
    this->flip_ud = flip_ud;
}

String CVCamera::_to_string() const
{
    return "[ CVCamera instance ]";
}

void CVCamera::set_threshold(double threshold)
{
    this->threshold = threshold;
}

Ref<Image> CVCamera::get_threshold_image()
{
    update_frame();
    if (frame_gray.empty()) return Ref<Image>();

    if (threshold <= 0.0)
    {
        cv::adaptiveThreshold(frame_gray, frame_tresh, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 33, 5);
    }
    else
    {
        cv::threshold(frame_gray, frame_tresh, threshold, 255, cv::THRESH_BINARY);
    }

    return mat_to_image(frame_tresh);
}

int CVCamera::find_rectangles(bool draw_on_overlay = false)
{
    if (frame_tresh.empty()) return 0;

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(frame_tresh, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    std::vector<std::vector<cv::Point>> rectangles;

    for (int i = 0; i < contours.size(); i++)
    {
        std::vector<cv::Point> approximation;

        // Approximate contour with lines
        cv::approxPolyDP(contours[i], approximation, cv::arcLength(contours[i], true) * 0.02, true);

        // Check for four corners
        if (approximation.size() == 4)
        {
            // Check for size
            cv::Rect bounding_box = cv::boundingRect(approximation);

            if (bounding_box.height > 20 && bounding_box.width > 20 && bounding_box.height < frame_raw.cols - 10 && bounding_box.width < frame_raw.rows - 10)
            {
                // Check for convexion
                if (cv::isContourConvex(approximation))
                {
                    // Save to array
                    rectangles.insert(rectangles.end(), approximation);

                    // Draw Outline
                    if (draw_on_overlay)
                    {
                        cv::polylines(frame_overlay, approximation, true, cv::Scalar(255, 0, 0));
                    }

                    // This array saves the edge lines create from subpixel accurate edge points
                    float subpix_edge_line_params[16];
                    cv::Mat subpix_edge_line_params_mat(cv::Size(4, 4), CV_32F, subpix_edge_line_params);

                    // Subdivide each of the 4 edges
                    for (int j = 0; j < approximation.size(); j++)
                    {
                        cv::Point line = approximation[(j + 1) % 4] - approximation[j];

                        StripDimensions strip_dimensions;

                        cv::Mat image_pixel_strip = calculateStripDimensions(line.x / 7, line.y / 7, strip_dimensions, draw_on_overlay);

                        cv::Point2f subpix_edge_points[6];

                        // Subdivision into 7 parts
                        for (int k = 0; k < 7; k++)
                        {
                            // Calculate Subdivision point
                            cv::Point subdivisionPoint = approximation[j] + (line * (k / 7.0));

                            // Draw Corner and Subdivision circles
                            if (draw_on_overlay)
                            {
                                cv::circle(frame_overlay, subdivisionPoint, 1, cv::Scalar(0, 255, 0));
                            }

                            // Skip the corner
                            if (k == 0)
                            {
                                continue;
                            }

                            // Compute Strip
                            cv::Point point_approx_edge;
                            point_approx_edge.x = (int)subdivisionPoint.x;
                            point_approx_edge.y = (int)subdivisionPoint.y;
                            computeStrip(&point_approx_edge, &strip_dimensions, &image_pixel_strip, draw_on_overlay);

                            // Simple sobel over the y direction
                            cv::Mat sobel_gradient_y;
                            cv::Sobel(image_pixel_strip, sobel_gradient_y, CV_8UC1, 0, 1);

                            double max_intensity = -1;
                            int max_intensity_index = 0;

                            // Finding the max value
                            for (int n = 0; n < strip_dimensions.stripLength - 2; ++n)
                            {
                                if (sobel_gradient_y.at<uchar>(n, 1) > max_intensity)
                                {
                                    max_intensity = sobel_gradient_y.at<uchar>(n, 1);
                                    max_intensity_index = n;
                                }
                            }

                            // Added in Sheet 3 - Ex7 (b) End *****************************************************************

                            // Added in Sheet 3 - Ex7 (d) Start *****************************************************************

                            // f(x) slide 7 -> y0 .. y1 .. y2
                            double y0, y1, y2;

                            // Point before and after
                            unsigned int max1 = max_intensity_index - 1, max2 = max_intensity_index + 1;

                            // If the index is at the border we are out of the stripe, then we will take 0
                            y0 = (max_intensity_index <= 0) ? 0 : sobel_gradient_y.at<uchar>(max1, 1);
                            y1 = sobel_gradient_y.at<uchar>(max_intensity_index, 1);
                            // If we are going out of the array of the sobel values
                            y2 = (max_intensity_index >= strip_dimensions.stripLength - 3) ? 0 : sobel_gradient_y.at<uchar>(max2, 1);

                            // Formula for calculating the x-coordinate of the vertex of a parabola, given 3 points with equal distances
                            // (xv means the x value of the vertex, d the distance between the points):
                            // xv = x1 + (d / 2) * (y2 - y0)/(2*y1 - y0 - y2)

                            // d = 1 because of the normalization and x1 will be added later
                            double pos = (y2 - y0) / (4 * y1 - 2 * y0 - 2 * y2);

                            // What happens when there is no solution -> /0 or Number == other Number
                            // If the found pos is not a number -> there is no solution
                            if (isnan(pos))
                            {
                                continue;
                            }

                            // Exact point with subpixel accuracy
                            cv::Point2d edge_center_subpix;

                            // Where is the edge (max gradient) in the picture?
                            int max_index_shift = max_intensity_index - (strip_dimensions.stripLength >> 1);

                            // Find the original edgepoint -> Is the pixel point at the top or bottom?
                            edge_center_subpix.x = (double)point_approx_edge.x + (((double)max_index_shift + pos) * strip_dimensions.stripeVecY.x);
                            edge_center_subpix.y = (double)point_approx_edge.y + (((double)max_index_shift + pos) * strip_dimensions.stripeVecY.y);

                            // Highlight the subpixel with blue color
                            if (draw_on_overlay)
                            {
                                cv::circle(frame_overlay, edge_center_subpix, 2, CV_RGB(255, 0, 0), -1);
                            }

                            // Save point (has to be k-1 as we only have an array of size 6 but loop through 7 points)
                            subpix_edge_points[k - 1] = edge_center_subpix;

                            // Added in Sheet 3 - Ex7 (d) End *****************************************************************
                        }

                        // Added in sheet 4 Ex9(a) - Start * ****************************************************************
                        // Fit line through all subpixel points
                        cv::Mat subpix_point_mat(cv::Size(1, 6), CV_32FC2, subpix_edge_points);
                        cv::fitLine(subpix_point_mat, subpix_edge_line_params_mat.col(j), cv::DIST_L2, 0, 0.01, 0.01);

                        // We need two points to draw the line
                        cv::Point p1;
                        // We have to jump through the 4x4 matrix, meaning the next value for the wanted line is in the next row -> +4
                        // d = -50 is the scalar -> Length of the line, g: Point + d*Vector
                        // p1<----Middle---->p2
                        //   <-----100----->
                        p1.x = (int)subpix_edge_line_params[8 + j] - (int)(50.0 * subpix_edge_line_params[j]);
                        p1.y = (int)subpix_edge_line_params[12 + j] - (int)(50.0 * subpix_edge_line_params[4 + j]);

                        cv::Point p2;
                        p2.x = (int)subpix_edge_line_params[8 + j] + (int)(50.0 * subpix_edge_line_params[j]);
                        p2.y = (int)subpix_edge_line_params[12 + j] + (int)(50.0 * subpix_edge_line_params[4 + j]);

                        // Draw line
                        if (draw_on_overlay)
                        {
                            cv::line(frame_overlay, p1, p2, CV_RGB(0, 255, 255), 1, 8, 0);
                        }
                    }

                    // Added in sheet 4 Ex9 (b)- Start *****************************************************************

                    // So far we stored the exact line parameters and show the lines in the image now we have to calculate the exact corners
                    std::array<cv::Point2f, 4> subpix_corners = calculateSubpixCorners(subpix_edge_line_params, draw_on_overlay);

                    // Ex9 (c)
                    getMarkerId(frame_tresh, subpix_corners, draw_on_overlay);
                }
            }
        }
    }

    return rectangles.size();
}

cv::Mat CVCamera::calculateStripDimensions(double dx, double dy, StripDimensions &st, bool drawOnOverlay = false)
{
    // Norm (euclidean distance) from the direction vector is the length (derived from the Pythagoras Theorem)
    double diffLength = sqrt(dx * dx + dy * dy);

    // Length proportional to the marker size
    st.stripLength = (int)(0.8 * diffLength);

    if (st.stripLength < 5)
        st.stripLength = 5;

    // Make stripeLength odd (because of the shift in nStop), Example 6: both sides of the strip must have the same length XXXOXXX
    // st.stripeLength |= 1;
    if (st.stripLength % 2 == 0)
        st.stripLength++;

    // E.g. stripeLength = 5 --> from -2 to 2: Shift -> half top, the other half bottom
    // st.nStop = st.stripeLength >> 1;
    st.nStop = st.stripLength / 2;
    st.nStart = -st.nStop;

    cv::Size stripeSize;

    // Sample a strip of width 3 pixels
    stripeSize.width = 3;
    stripeSize.height = st.stripLength;

    // Normalized direction vector
    st.stripeVecX.x = dx / diffLength;
    st.stripeVecX.y = dy / diffLength;

    // Normalized perpendicular direction vector (rotated 90  clockwise, rotation matrix)
    st.stripeVecY.x = st.stripeVecX.y;
    st.stripeVecY.y = -st.stripeVecX.x;

    // 8 bit unsigned char with 1 channel, gray
    return cv::Mat(stripeSize, CV_8UC1);
}

void CVCamera::computeStrip(cv::Point *centerPoint, StripDimensions *strip, cv::Mat *outImagePixelStrip, bool drawOnOverlay = false)
{
    // Iterate over width (3 pixels)
    for (int m = -1; m <= 1; m++)
    {
        for (int n = strip->nStart; n <= strip->nStop; n++)
        {
            cv::Point2f subPixel;

            // m -> going over the 3 pixel thickness of the stripe, n -> over the length of the stripe, direction comes from the orthogonal vector in st
            // Going from bottom to top and defining the pixel coordinate for each pixel belonging to the stripe
            subPixel.x = (double)centerPoint->x + ((double)m * strip->stripeVecX.x) + ((double)n * strip->stripeVecY.x);
            subPixel.y = (double)centerPoint->y + ((double)m * strip->stripeVecX.y) + ((double)n * strip->stripeVecY.y);

            if (drawOnOverlay)
            {
                // Just for markings in the image!
                cv::Point p2;
                p2.x = (int)subPixel.x;
                p2.y = (int)subPixel.y;

                cv::circle(frame_overlay, p2, 1, CV_RGB(255, 0, 255), -1);
            }

            // Combined Intensity of the subpixel
            int pixelIntensity = subpixSampleSafe(frame_gray, subPixel);
            // int pixelIntensity = (((m+1)+n) % 2) * 255; // TEST

            // Converte from index to pixel coordinate
            // m (Column, real) -> -1,0,1 but we need to map to 0,1,2 -> add 1 to 0..2
            int w = m + 1;

            // n (Row, real) -> add stripelenght >> 1 to shift to 0..stripeLength
            // n=0 -> -length/2, n=length/2 -> 0 ........ + length/2
            int h = n + (strip->stripLength >> 1);

            // Set pointer to correct position and safe subpixel intensity
            outImagePixelStrip->at<uchar>(h, w) = (uchar)pixelIntensity;

            // Added in Sheet 3 - Ex7 (a) End *****************************************************************
        }
    }
}

int CVCamera::subpixSampleSafe(const cv::Mat &pSrc, const cv::Point2f &p)
{
    int x = int(floorf(p.x));
    int y = int(floorf(p.y));
    if (x < 0 || x >= pSrc.cols - 1 || y < 0 || y >= pSrc.rows - 1)
        return 127;
    int dx = int(256 * (p.x - floorf(p.x)));
    int dy = int(256 * (p.y - floorf(p.y)));
    unsigned char *i = (unsigned char *)((pSrc.data + y * pSrc.step) + x);
    int a = i[0] + ((dx * (i[1] - i[0])) >> 8);
    i += pSrc.step;
    int b = i[0] + ((dx * (i[1] - i[0])) >> 8);
    return a + ((dy * (b - a)) >> 8);
}

std::array<cv::Point2f, 4> CVCamera::calculateSubpixCorners(float subpix_line_params[16], bool draw_on_overlay)
{
    std::array<cv::Point2f, 4> subpix_corners;

    // Calculate the intersection points of both lines
    for (int i = 0; i < 4; ++i)
    {
        // Go through the corners of the rectangle, 3 -> 0
        int j = (i + 1) % 4;

        double x0, x1, y0, y1, u0, u1, v0, v1;

        // We have to jump through the 4x4 matrix, meaning the next value for the wanted line is in the next row -> +4
        // g: Point + d*Vector
        // g1 = (x0,y0) + scalar0*(u0,v0) == g2 = (x1,y1) + scalar1*(u1,v1)
        x0 = subpix_line_params[i + 8];
        y0 = subpix_line_params[i + 12];
        x1 = subpix_line_params[j + 8];
        y1 = subpix_line_params[j + 12];

        // Direction vector
        u0 = subpix_line_params[i];
        v0 = subpix_line_params[i + 4];
        u1 = subpix_line_params[j];
        v1 = subpix_line_params[j + 4];

        // (x|y) = p + s * vec --> Vector Equation

        // (x|y) = p + (Ds / D) * vec

        // p0.x = x0; p0.y = y0; vec0.x= u0; vec0.y=v0;
        // p0 + s0 * vec0 = p1 + s1 * vec1
        // p0-p1 = vec(-vec0 vec1) * vec(s0 s1)

        // s0 = Ds0 / D (see cramer's rule)
        // s1 = Ds1 / D (see cramer's rule)
        // Ds0 = -(x0-x1)v1 + (y0-y1)u1 --> You need to just calculate one, here Ds0

        // (x|y) = (p * D / D) + (Ds * vec / D)
        // (x|y) = (p * D + Ds * vec) / D

        // x0 * D + Ds0 * u0 / D    or   x1 * D + Ds1 * u1 / D     --> a / D
        // y0 * D + Ds0 * v0 / D    or   y1 * D + Ds1 * v1 / D     --> b / D

        // (x|y) = a / c;

        // Cramer's rule
        // 2 unknown a,b -> Equation system
        double a = x1 * u0 * v1 - y1 * u0 * u1 - x0 * u1 * v0 + y0 * u0 * u1;
        double b = -x0 * v0 * v1 + y0 * u0 * v1 + x1 * v0 * v1 - y1 * v0 * u1;

        // Calculate the cross product to check if both direction vectors are parallel -> = 0
        // c -> Determinant = 0 -> linear dependent -> the direction vectors are parallel -> No division with 0
        double c = v1 * u0 - v0 * u1;
        if (fabs(c) < 0.001)
        {
            std::cout << "lines parallel" << std::endl;
            continue;
        }

        // We have checked for parallelism of the direction vectors
        // -> Cramer's rule, now divide through the main determinant
        a /= c;
        b /= c;

        // Exact corner
        subpix_corners[i].x = a;
        subpix_corners[i].y = b;

        // Added in sheet 4 Ex9.b)- End *******************************************************************

        if (draw_on_overlay)
        {
            cv::Point point_draw;
            point_draw.x = (int)subpix_corners[i].x;
            point_draw.y = (int)subpix_corners[i].y;

            circle(frame_overlay, point_draw, 5, CV_RGB(255, 255, 0), -1); // Added in sheet 4 Ex9.c)
        }
    } // End of the loop to extract the exact corners

    return subpix_corners;
}

int CVCamera::getMarkerId(cv::Mat frame_src, std::array<cv::Point2f, 4> subpix_corners, bool draw_marker_id = false)
{
    // Create transformation matrix
    std::array<cv::Point2f, 4> stencil_corners;
    stencil_corners[0] = cv::Point2f(-0.5, -0.5);
    stencil_corners[1] = cv::Point2f(5.5, -0.5);
    stencil_corners[2] = cv::Point2f(5.5, 5.5);
    stencil_corners[3] = cv::Point2f(-0.5, 5.5);

    cv::Mat perspective_transform_mat(cv::Size(3, 3), CV_32FC1);
    perspective_transform_mat = cv::getPerspectiveTransform(subpix_corners, stencil_corners);

    // Create stencil to check
    cv::Mat stencil_mat = cv::Mat(cv::Size(6, 6), CV_8UC1);

    cv::warpPerspective(frame_src, stencil_mat, perspective_transform_mat, cv::Size(6, 6));

    // Retresh for corner pieces
    cv::threshold(stencil_mat, stencil_mat, 200, 256, cv::THRESH_BINARY);

    // Discard everything that doesnt have a black border
    for (int i = 0; i < 6; i++)
    {
        if (stencil_mat.at<uchar>(0, i) > 0 || stencil_mat.at<uchar>(i, 0) > 0 || stencil_mat.at<uchar>(5, i) > 0 || stencil_mat.at<uchar>(i, 5) > 0)
        {
            return -1;
        }
    }

    std::array<std::bitset<16>, 4> codes;
    // Check all possible rotations of the marker at once
    for (int i = 1; i < 5; i++)
    {
        for (int j = 1; j < 5; j++)
        {
            // idx of position in 6x6 matrix transfered to 4x4 matrix
            int position = (j - 1) + ((i - 1) * 4);

            // Save everything in bitset
            codes[0][position] = (stencil_mat.at<uchar>(i, j) == 0);
            codes[1][position] = (stencil_mat.at<uchar>(j, 5 - i) == 0);
            codes[2][position] = (stencil_mat.at<uchar>(5 - i, 5 - j) == 0);
            codes[3][position] = (stencil_mat.at<uchar>(5 - j, i) == 0);
        }
    }

    // Check if there is any symmetric sides
    if (codes[0] == codes[2] || codes[1] == codes[3])
    {
        return -1;
    }

    // Find smallest code and mark it as the right orientation
    int code = codes[0].to_ulong();
    int angle = 0;
    for (int i = 1; i < 4; i++)
    {
        unsigned long current_code = codes[i].to_ulong();
        if (current_code < code)
        {
            code = current_code;
            angle = i;
        }
    }

    // Draw text
    if (draw_marker_id)
    {
        std::ostringstream ss;
        ss << std::hex << code;
        std::string result = ss.str();
        cv::putText(frame_overlay, result, subpix_corners[0], cv::FONT_HERSHEY_SIMPLEX, 5, CV_RGB(255, 255, 0));
    }

    // Draw "Up" edge Marker
    if (draw_marker_id)
    {
        cv::Point2f upper_edge_midpoint = (subpix_corners[angle] + subpix_corners[(angle + 1) % 4]) * 0.5;
        cv::Point2f above_point = cv::Point2f(upper_edge_midpoint);
        above_point.y = cv::max(above_point.y - 20.0f, 0.0f);

        cv::arrowedLine(frame_overlay, upper_edge_midpoint, above_point, CV_RGB(255, 255, 0));
    }

    // Added in Exercise 5 - Start *****************************************************************

    // Correct the order of the corners, if 0 -> already have the 0 degree position
    if (angle != 0)
    {
        cv::Point2f corrected_corners[4];
        // Smallest id represents the x-axis, we put the values in the corrected_corners array
        for (int i = 0; i < 4; i++)
            corrected_corners[(i + angle) % 4] = subpix_corners[i];
        // We put the values back in the array in the sorted order
        for (int i = 0; i < 4; i++)
            subpix_corners[i] = corrected_corners[i];
    }

    /*--- NEW FOR PnP begin ---*/
    int max_d = cv::max(frame_raw.rows, frame_raw.cols);
    int cx = frame_raw.cols / 2.0;
    int cy = frame_raw.rows / 2.0;
    float fx = max_d;
    float fy = max_d;
    cv::Point imgCenter(cx, cy);

    cv::Mat _Kmat = (cv::Mat_<double>(3, 3) << fx, 0., cx,
                     0., fy, cy,
                     0., 0., 1.);

    cv::Mat distCoeffs = cv::Mat(1, 4, CV_64FC1, {0.0, 0.0, 0.0, 0.0}); // no distortions

    double kMarkerSize = 0.04346;     // 100.0;
    double pos0 = kMarkerSize / 2.0f; // half the marker size
    cv::Point3f mcLL(-pos0, -pos0, 0.0);  // lower left
    cv::Point3f mcLR(pos0, -pos0, 0.0);   // lower right
    cv::Point3f mcUR(pos0, pos0, 0.0);    // upper right
    cv::Point3f mcUL(-pos0, pos0, 0.0);   // upper left

    return code;
}