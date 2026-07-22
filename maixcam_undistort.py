import math


DEFAULT_PROFILE = "640x480"


CALIBRATION_PROFILES = {
    "640x480": {
        "image_size": {"width": 640, "height": 480},
        "camera_matrix": [
            [514.3136024345761, 0.0, 292.5247656284545],
            [0.0, 507.55458235367735, 229.72256357291425],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [
            -0.03341519866100838,
            0.1740342002882485,
            -0.0019012865532681198,
            0.000669095526770117,
            -0.4638256098373115,
        ],
        "quality": "excellent",
        "rms_px": 0.23510546274388264,
    },
    "1280x720": {
        "image_size": {"width": 1280, "height": 720},
        "camera_matrix": [
            [757.0971130316997, 0.0, 603.7223129792321],
            [0.0, 757.440698837427, 350.073217924235],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [
            -0.022900369644640078,
            0.025943103297200305,
            0.001121334119703158,
            0.003639890766278346,
            -0.00891342932420424,
        ],
        "quality": "excellent",
        "rms_px": 0.3383,
    },
    "1920x1080": {
        "image_size": {"width": 1920, "height": 1080},
        "camera_matrix": [
            [1143.0946257154187, 0.0, 896.4532575281461],
            [0.0, 1144.1474341388564, 510.57728770616774],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [
            0.0005984764877075766,
            0.005210724793890415,
            -0.004240303855917878,
            -0.001507003457221399,
            -0.06995550335257925,
        ],
        "quality": "good",
        "rms_px": 0.5668,
    },
    "2560x1440": {
        "image_size": {"width": 2560, "height": 1440},
        "camera_matrix": [
            [1515.9036600832476, 0.0, 1199.6779616900058],
            [0.0, 1519.8775768310313, 683.9479748274256],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [
            -0.013509024571458738,
            0.05079896242387953,
            -0.00351894087128485,
            3.747095318297921e-05,
            -0.10236477292859712,
        ],
        "quality": "usable_check_edges",
        "rms_px": 0.8306,
    },
}


DEFAULT_CALIBRATION = CALIBRATION_PROFILES[DEFAULT_PROFILE]


def _copy_matrix(matrix):
    return [[float(v) for v in row] for row in matrix]


def _copy_coeffs(coeffs):
    return [float(v) for v in coeffs]


def _image_size_from_calibration(calib):
    size = calib.get("image_size", {})
    return int(size["width"]), int(size["height"])


def _profile_from_size(width, height):
    return "%dx%d" % (int(width), int(height))


def normalize_profile(profile=None, width=None, height=None):
    if profile is None:
        if width is not None and height is not None:
            profile = _profile_from_size(width, height)
        else:
            profile = DEFAULT_PROFILE
    elif isinstance(profile, (tuple, list)) and len(profile) == 2:
        profile = _profile_from_size(profile[0], profile[1])

    key = str(profile).lower()
    key = key.replace(" ", "")
    key = key.replace("*", "x")
    key = key.replace("×", "x")

    if key not in CALIBRATION_PROFILES:
        raise ValueError(
            "Unsupported calibration profile %s, supported: %s"
            % (profile, ", ".join(supported_profiles()))
        )
    return key


def supported_profiles():
    return list(CALIBRATION_PROFILES.keys())


class CameraUndistorter:
    def __init__(self, profile=None, calibration=None):
        if calibration is None:
            self.profile = normalize_profile(profile)
            calibration = CALIBRATION_PROFILES[self.profile]
        else:
            self.profile = profile or "custom"

        self.image_size = _image_size_from_calibration(calibration)
        self.camera_matrix = _copy_matrix(calibration["camera_matrix"])
        self.dist_coeffs = _copy_coeffs(calibration["dist_coeffs"])
        self.quality = calibration.get("quality", "unknown")
        self.rms_px = calibration.get("rms_px", None)

    def assert_image_size(self, width, height):
        if (int(width), int(height)) != self.image_size:
            raise ValueError(
                "Image size %dx%d does not match calibration %dx%d"
                % (width, height, self.image_size[0], self.image_size[1])
            )

    def _standard_coeffs(self):
        coeffs = list(self.dist_coeffs) + [0.0] * max(0, 5 - len(self.dist_coeffs))
        return coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]

    def normalize_pixel(self, x, y):
        fx = self.camera_matrix[0][0]
        fy = self.camera_matrix[1][1]
        cx = self.camera_matrix[0][2]
        cy = self.camera_matrix[1][2]
        return (float(x) - cx) / fx, (float(y) - cy) / fy

    def pixel_from_normalized(self, x, y):
        fx = self.camera_matrix[0][0]
        fy = self.camera_matrix[1][1]
        cx = self.camera_matrix[0][2]
        cy = self.camera_matrix[1][2]
        return fx * float(x) + cx, fy * float(y) + cy

    def undistort_normalized(self, x_distorted, y_distorted, iterations=15):
        k1, k2, p1, p2, k3 = self._standard_coeffs()
        xd = float(x_distorted)
        yd = float(y_distorted)
        x = xd
        y = yd

        for _ in range(iterations):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            if abs(radial) < 1e-12:
                break
            dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (xd - dx) / radial
            y = (yd - dy) / radial

        return x, y

    def undistort_point(self, x, y, iterations=15):
        xn, yn = self.normalize_pixel(x, y)
        xu, yu = self.undistort_normalized(xn, yn, iterations=iterations)
        return self.pixel_from_normalized(xu, yu)

    def undistort_points(self, points, iterations=15):
        out = []
        for point in points:
            out.append(self.undistort_point(point[0], point[1], iterations=iterations))
        return out

    def pixel_to_ray(self, x, y, iterations=15, normalize=False):
        xn, yn = self.normalize_pixel(x, y)
        xu, yu = self.undistort_normalized(xn, yn, iterations=iterations)
        if not normalize:
            return xu, yu, 1.0
        length = math.sqrt(xu * xu + yu * yu + 1.0)
        return xu / length, yu / length, 1.0 / length

    def distort_point(self, x, y):
        k1, k2, p1, p2, k3 = self._standard_coeffs()
        xu, yu = self.normalize_pixel(x, y)
        r2 = xu * xu + yu * yu
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        xd = xu * radial + 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
        yd = yu * radial + p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
        return self.pixel_from_normalized(xd, yd)

    def maix_lens_corr(self, img, strength=1.0, zoom=1.0, x_corr=0.0, y_corr=0.0):
        if not hasattr(img, "lens_corr"):
            raise AttributeError("Image object has no lens_corr method")
        try:
            return img.lens_corr(strength=strength, zoom=zoom, x_corr=x_corr, y_corr=y_corr)
        except TypeError:
            return img.lens_corr(strength, zoom, x_corr, y_corr)


_UNDISTORTER_CACHE = {}


def get_undistorter(profile=None, width=None, height=None):
    key = normalize_profile(profile, width=width, height=height)
    if key not in _UNDISTORTER_CACHE:
        _UNDISTORTER_CACHE[key] = CameraUndistorter(key)
    return _UNDISTORTER_CACHE[key]


UNDISTORTER = get_undistorter(DEFAULT_PROFILE)


def undistort_point(x, y, profile=None, width=None, height=None):
    return get_undistorter(profile, width=width, height=height).undistort_point(x, y)


def undistort_points(points, profile=None, width=None, height=None):
    return get_undistorter(profile, width=width, height=height).undistort_points(points)


def pixel_to_ray(x, y, profile=None, width=None, height=None, normalize=False):
    return get_undistorter(profile, width=width, height=height).pixel_to_ray(
        x,
        y,
        normalize=normalize,
    )


def profile_info(profile=None, width=None, height=None):
    key = normalize_profile(profile, width=width, height=height)
    calib = CALIBRATION_PROFILES[key]
    return {
        "profile": key,
        "image_size": calib["image_size"],
        "quality": calib.get("quality", "unknown"),
        "rms_px": calib.get("rms_px", None),
    }
