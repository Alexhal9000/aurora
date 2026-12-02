"""Step-based progress for long single-scan tools.

Batch tools report progress per scan on the shared `progress_group` channel. Tools that
work on one scan but still take long (random landmarking, saving landmarks, mesh cleanup,
snapping, semi-landmarks, ...) have no per-scan loop, so they report their stages instead,
through the same channel and the same message shape:

    current = the step now running (1-based; 0 = starting), total = number of steps,
    progress = fraction of steps already finished, custom_message = what the step does.

Stages take very different times (an ANTs registration vs. a file write), so an ETA
learned from earlier steps would be wrong. `timing: 'elapsed'` tells the client to show
time elapsed instead of time left. engineJobs records how long each step took in the job
history (~/.aurora/job_history.jsonl), so typical step ratios can later be learned there
to estimate time left for these tools too.

A step tool whose work adapts to the machine (e.g. the landmark upload fit's RANSAC pool)
can add `resource_tier` ({"level", "reason"}, see alpacaRansacWorker.plan_pool_with_tier):
the client then shows the "Optimized" capsule on the bar, as the batch tools do.
"""

from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync


def send_step_progress(step, total_steps, message, scan_name='', resource_tier=None):
    """Report that step `step` of `total_steps` (`message`) has started. Best effort.
    resource_tier: optional {"level", "reason"} for the "Optimized" capsule."""
    channel_layer = get_channel_layer()
    if channel_layer is None or total_steps <= 0:
        return
    step = max(0, min(int(step), int(total_steps)))
    event = {
        'type': 'send_progress',
        'progress': max(0.0, (step - 1) / total_steps) if step > 0 else 0,
        'scan_name': scan_name,
        'custom_message': message,
        'total': int(total_steps),
        'current': step,
        'timing': 'elapsed',
    }
    if resource_tier and resource_tier.get('level'):
        event['resource_tier'] = {
            'level': resource_tier.get('level'),
            'reason': resource_tier.get('reason'),
        }
    try:
        async_to_sync(channel_layer.group_send)('progress_group', event)
    except Exception as e:  # progress is cosmetic; never fail the tool over it
        print(f"send_step_progress: could not send progress ({e})")


class StepProgress:
    """Small convenience for a view: `steps = StepProgress(4, filename)`, then
    `steps.start()` once and `steps(2, 'Removing islands')` at each stage."""

    def __init__(self, total_steps, scan_name='', title=''):
        self.total = int(total_steps)
        self.scan_name = scan_name or ''
        self.title = title
        self.resource_tier = None
        self._last = (0, title)  # (step, message) last sent, re-sent when the tier arrives

    def start(self, title=None):
        self._last = (0, title or self.title)
        send_step_progress(0, self.total, self._last[1], self.scan_name, self.resource_tier)

    def __call__(self, step, message):
        self._last = (step, message)
        send_step_progress(step, self.total, message, self.scan_name, self.resource_tier)

    def set_resource_tier(self, tier):
        """Show the "Optimized" capsule from now on (re-sends the current step with it)."""
        self.resource_tier = tier
        send_step_progress(self._last[0], self.total, self._last[1], self.scan_name, tier)
