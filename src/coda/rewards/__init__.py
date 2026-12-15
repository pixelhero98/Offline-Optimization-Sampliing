"""Optional frozen reward models."""


def scorer(video, assets, test):
    if video:
        from .video import VideoReward

        return VideoReward(assets)
    from .image import ImageRewards

    return ImageRewards(assets, test)
