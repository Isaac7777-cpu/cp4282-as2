from copy import deepcopy
from shared.training_config import DSSIMTrainingConfig
import warp as wp


@wp.func
def _dssim_reflect(index: int, size: int) -> int:
    if size == 1:
        return 0
    period = 2 * (size - 1)
    folded = index % period
    if folded < 0:
        folded = folded + period
    return wp.min(folded, period - folded)


@wp.func
def _dssim_floor_div(value: int, divisor: int) -> int:
    if value < 0:
        return -((-value + divisor - 1) // divisor)
    return value // divisor


@wp.func
def _dssim_tap_count(pixel: int, centre: int, radius: int, size: int) -> int:
    if size == 1:
        return 2 * radius + 1

    lo = centre - radius
    hi = centre + radius
    if lo >= 0 and hi < size:
        if lo <= pixel and pixel <= hi:
            return 1
        return 0

    # Unreflected indices that map to pixel are congruent to
    # pixel or -pixel modulo period. The endpoints have one residue.
    period = 2 * (size - 1)
    count = _dssim_floor_div(hi - pixel, period) - _dssim_floor_div(
        lo - 1 - pixel, period
    )
    if pixel > 0 and pixel < size - 1:
        count = count + (
            _dssim_floor_div(hi + pixel, period)
            - _dssim_floor_div(lo - 1 + pixel, period)
        )
    return count


@wp.func
def _dssim_nonnegative(value: wp.vec3) -> wp.vec3:
    return wp.vec3(wp.max(value[0], 0.0), wp.max(value[1], 0.0), wp.max(value[2], 0.0))


@wp.func
def _dssim_factors(
    mean_x: wp.vec3,
    mean_y: wp.vec3,
    variance_x: wp.vec3,
    variance_y: wp.vec3,
    covariance: wp.vec3,
):
    c1 = wp.vec3(0.0001)
    c2 = wp.vec3(0.0009)
    a = 2.0 * wp.cw_mul(mean_x, mean_y) + c1
    b = 2.0 * covariance + c2
    c = wp.cw_mul(mean_x, mean_x) + wp.cw_mul(mean_y, mean_y) + c1
    d = _dssim_nonnegative(variance_x) + variance_y + c2
    return a, b, c, d


@wp.kernel(enable_backward=False)
def box_filter_horizontal(
    image: wp.array[wp.vec3],
    targets: wp.array[wp.vec3],
    view_ids: wp.array[wp.int32],
    width: int,
    height: int,
    radius: int,
    row_sums: wp.array2d[wp.vec3],
):
    thread = int(wp.tid())
    pixels = width * height
    batch_view = thread // pixels
    pixel = thread % pixels
    row = pixel // width
    column = pixel % width
    image_row = batch_view * pixels + row * width
    target_row = view_ids[batch_view] * pixels + row * width

    sum_x = wp.vec3(0.0)
    sum_y = wp.vec3(0.0)
    sum_xx = wp.vec3(0.0)
    sum_yy = wp.vec3(0.0)
    sum_xy = wp.vec3(0.0)
    for offset in range(-radius, radius + 1):
        sample_column = _dssim_reflect(column + offset, width)
        x = image[image_row + sample_column]
        y = targets[target_row + sample_column]
        sum_x = sum_x + x
        sum_y = sum_y + y
        sum_xx = sum_xx + wp.cw_mul(x, x)
        sum_yy = sum_yy + wp.cw_mul(y, y)
        sum_xy = sum_xy + wp.cw_mul(x, y)

    row_sums[thread, 0] = sum_x
    row_sums[thread, 1] = sum_y
    row_sums[thread, 2] = sum_xx
    row_sums[thread, 3] = sum_yy
    row_sums[thread, 4] = sum_xy


@wp.kernel(enable_backward=False)
def box_filter_vertical(
    row_sums: wp.array2d[wp.vec3],
    width: int,
    height: int,
    radius: int,
    statistics: wp.array2d[wp.vec3],
):
    thread = int(wp.tid())
    pixels = width * height
    batch_start = (thread // pixels) * pixels
    pixel = thread % pixels
    row = pixel // width
    column = pixel % width

    sum_x = wp.vec3(0.0)
    sum_y = wp.vec3(0.0)
    sum_xx = wp.vec3(0.0)
    sum_yy = wp.vec3(0.0)
    sum_xy = wp.vec3(0.0)

    for offset in range(-radius, radius + 1):
        sample_row = _dssim_reflect(row + offset, height)
        idx = batch_start + sample_row * width + column
        sum_x = sum_x + row_sums[idx, 0]
        sum_y = sum_y + row_sums[idx, 1]
        sum_xx = sum_xx + row_sums[idx, 2]
        sum_yy = sum_yy + row_sums[idx, 3]
        sum_xy = sum_xy + row_sums[idx, 4]

    window = 2 * radius + 1
    inverse_area = 1.0 / float(window * window)
    mean_x = sum_x * inverse_area
    mean_y = sum_y * inverse_area

    statistics[thread, 0] = mean_x
    statistics[thread, 1] = mean_y
    # Preserve the raw rendered variance so backward can apply the clamp mask.
    statistics[thread, 2] = sum_xx * inverse_area - wp.cw_mul(mean_x, mean_x)
    statistics[thread, 3] = _dssim_nonnegative(
        sum_yy * inverse_area - wp.cw_mul(mean_y, mean_y)
    )
    statistics[thread, 4] = sum_xy * inverse_area - wp.cw_mul(mean_x, mean_y)


@wp.kernel(enable_backward=False)
def dssim_loss_terms(
    statistics: wp.array2d[wp.vec3],
    loss_terms: wp.array[wp.float32],
):
    i = wp.tid()
    a, b, c, d = _dssim_factors(
        statistics[i, 0],
        statistics[i, 1],
        statistics[i, 2],
        statistics[i, 3],
        statistics[i, 4],
    )
    ssim = wp.cw_div(wp.cw_mul(a, b), wp.cw_mul(c, d))
    loss_terms[i] = 0.5 * (1.0 - (ssim[0] + ssim[1] + ssim[2]) / 3.0)


@wp.kernel(enable_backward=False)
def dssim_gradient_cached(
    image: wp.array[wp.vec3],
    targets: wp.array[wp.vec3],
    view_ids: wp.array[wp.int32],
    statistics: wp.array2d[wp.vec3],
    width: int,
    height: int,
    radius: int,
    view_count: int,
    dssim_gradient: wp.array[wp.vec3],
):
    thread = int(wp.tid())
    pixels = width * height
    batch_view = thread // pixels
    pixel = thread % pixels
    row = pixel // width
    column = pixel % width
    x = image[thread]
    y = targets[view_ids[batch_view] * pixels + pixel]
    gradient = wp.vec3(0.0)

    for centre_row in range(wp.max(0, row - radius), wp.min(height, row + radius + 1)):
        row_count = _dssim_tap_count(row, centre_row, radius, height)
        for centre_column in range(
            wp.max(0, column - radius), wp.min(width, column + radius + 1)
        ):
            column_count = _dssim_tap_count(column, centre_column, radius, width)
            i = batch_view * pixels + centre_row * width + centre_column
            mean_x = statistics[i, 0]
            mean_y = statistics[i, 1]
            variance_x = statistics[i, 2]
            a, b, c, d = _dssim_factors(
                mean_x, mean_y, variance_x, statistics[i, 3], statistics[i, 4]
            )

            cd = wp.cw_mul(c, d)
            ssim = wp.cw_div(wp.cw_mul(a, b), cd)
            variance_mask = wp.vec3(
                1.0 if variance_x[0] > 0.0 else 0.0,
                1.0 if variance_x[1] > 0.0 else 0.0,
                1.0 if variance_x[2] > 0.0 else 0.0,
            )

            # Factor out 1 / window**2 and applyt it after summing the taps.
            da = 2.0 * mean_y
            db = 2.0 * (y - mean_y)
            dc = 2.0 * mean_x
            dd = 2.0 * wp.cw_mul(x - mean_x, variance_mask)
            ds = wp.cw_div(wp.cw_mul(b, da) + wp.cw_mul(a, db), cd)
            ds = ds - wp.cw_mul(ssim, wp.cw_div(dc, c) + wp.cw_div(dd, d))
            gradient = gradient + ds * float(row_count * column_count)

    window = 2 * radius + 1
    normaliser = 3.0 * float(pixels * view_count) * float(window * window)
    dssim_gradient[thread] = gradient * (-0.5 / normaliser)


@wp.kernel(enable_backward=False)
def blend_loss_gradients(
    dssim_gradient: wp.array[wp.vec3],
    weight: float,
    pixel_gradient: wp.array[wp.vec3],
):
    i = int(wp.tid())
    pixel_gradient[i] = (1.0 - weight) * pixel_gradient[i] + weight * dssim_gradient[i]


class DSSIMComputer:
    def __init__(self, width, height, max_views_per_batch, device):
        self.width = width
        self.height = height
        self.max_views_per_batch = max_views_per_batch
        self.device = device

        capacity = width * height * max_views_per_batch
        self.row_sums = wp.empty((capacity, 5), dtype=wp.vec3, device=device)
        self.statistics = wp.empty((capacity, 5), dtype=wp.vec3, device=device)
        self.loss_terms = wp.empty(capacity, dtype=wp.float32, device=device)
        self.dssim_gradient = wp.empty(capacity, dtype=wp.vec3, device=device)

    def compute(
        self,
        image,
        targets,
        view_ids,
        pixel_gradient,
        window,
        stride,
        view_count,
        weight,
        download_loss=True,
    ):
        if stride != 1:
            raise ValueError("D-SSIM requires stride=1.")
        if not 1 <= window <= 31 or window % 2 == 0:
            raise ValueError("D-SSIM window must be odd and in [1, 31].")
        if not 1 <= view_count <= self.max_views_per_batch:
            raise ValueError("View count exceeds the D-SSIM buffer capacity.")
        if pixel_gradient is None and not download_loss:
            return None

        width, height = self.width, self.height
        count = width * height * view_count
        radius = window // 2

        # Compute the required statistics
        wp.launch(
            box_filter_horizontal,
            dim=count,
            inputs=[image, targets, view_ids, width, height, radius],
            outputs=[self.row_sums],
            device=self.device,
        )
        wp.launch(
            box_filter_vertical,
            dim=count,
            inputs=[self.row_sums, width, height, radius],
            outputs=[self.statistics],
            device=self.device,
        )

        if download_loss:
            wp.launch(
                dssim_loss_terms,
                dim=count,
                inputs=[self.statistics],
                outputs=[self.loss_terms],
                device=self.device,
            )
        if pixel_gradient is not None:
            wp.launch(
                dssim_gradient_cached,
                dim=count,
                inputs=[
                    image,
                    targets,
                    view_ids,
                    self.statistics,
                    width,
                    height,
                    radius,
                    view_count,
                ],
                outputs=[self.dssim_gradient],
                device=self.device,
            )
            wp.launch(
                blend_loss_gradients,
                dim=count,
                inputs=[self.dssim_gradient, weight],
                outputs=[pixel_gradient],
                device=self.device,
            )

        if download_loss:
            return float(wp.utils.array_sum(self.loss_terms, value_count=count)) / count
        return None


class DSSIMLossMixin:
    """Blend D-SSIM into the image gradient during these refinement."""

    def __init__(self, *args, loss_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_config = deepcopy(DSSIMTrainingConfig.DEFAULTS["loss"])
        if loss_config is not None:
            self.loss_config.update(loss_config)

        self.dssim_stage = 0
        self.dssim = DSSIMComputer(
            self.width, self.height, self.max_views_per_batch, self.device
        )

    def _dssim_activate(self):
        return self.loss_config["mode"] == "mse_dssim" and self.dssim_stage == 1

    def _requires_dense_path(self):
        return self._dssim_activate() or super()._requires_dense_path()

    def _auxiliary_loss(self, mse, view_ids, download_loss):
        if not self._dssim_activate():
            return super()._auxiliary_loss(mse, view_ids, download_loss)

        weight = self.loss_config["dssim_weight"]
        dssim = self.dssim.compute(
            self.image,
            self.targets,
            self.tiles.view_ids,
            self.pixel_gradient,
            self.loss_config["dssim_window"],
            1,
            len(view_ids),
            weight,
            download_loss=download_loss,
        )
        if not download_loss:
            return None, dssim, "dssim"
        if dssim is None:
            raise RuntimeError(
                "DSSIMComputer.compute() did not return the requested loss."
            )

        loss = (1.0 - weight) * mse + weight * dssim
        return loss, dssim, "dssim"

    def advance_dssim_stage(self):
        self.dssim_stage = 1

    def evaluate_components(self, view_ids):
        view_ids = tuple(int(view_id) for view_id in view_ids)
        if not view_ids:
            raise ValueError("Evaluation requires at least one view")

        active = self._dssim_activate()
        weight = self.loss_config["dssim_weight"] if active else 0.0
        total_mse = 0.0
        total_dssim = 0.0

        for view_id in (*view_ids[1:], view_ids[0]):
            self._render_view(view_id)
            total_mse += float(self.loss.numpy()[0])
            if active:
                total_dssim += self.dssim.compute(
                    self.image,
                    self.targets,
                    self.tiles.view_ids,
                    None,
                    self.loss_config["dssim_window"],
                    1,
                    1,
                    weight,
                    download_loss=True,
                )

        mse = total_mse / len(view_ids)
        dssim = total_dssim / len(view_ids)
        objective = (1.0 - weight) * mse + weight * dssim
        return objective, mse, dssim

    def evaluate(self, view_ids):
        if self.loss_config["mode"] == "mse_dssim":
            return self.evaluate_components(view_ids)
        return super().evaluate(view_ids)
