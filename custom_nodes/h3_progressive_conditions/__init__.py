"""Conditioning metadata the H3 progressive sampler requires on Core H3 conditioning."""

import node_helpers


class H3ProgressiveFrameCount:
    """Publish the aligned frame count of an H3 joint AV latent to its conditioning.

    The T8 progressive first sample checks ``minimax_frame_count`` against the
    latent it receives. Text-to-video conditioning carries none, and Core H3
    image-to-video conditioning carries it only on some paths, so annotate the
    exact count the latent implies instead of guessing from the requested length.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "av_latent": ("LATENT",)}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "annotate"
    CATEGORY = "conditioning/minimax"

    def annotate(self, conditioning, av_latent):
        video, _ = av_latent["samples"].unbind()
        latent_frames = video.shape[2]
        if latent_frames < 2 or (latent_frames - 2) % 5:
            raise ValueError(f"Unexpected H3 video latent length: {latent_frames}")
        frame_count = 5 + (latent_frames - 2) // 5 * 17
        return (node_helpers.conditioning_set_values(conditioning, {"minimax_frame_count": frame_count}),)


NODE_CLASS_MAPPINGS = {"H3ProgressiveFrameCount": H3ProgressiveFrameCount}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ProgressiveFrameCount": "H3 Frame Count for Progressive Sampling"}
