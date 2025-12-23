CONTROLLER_HEART_BEAT_EXPIRATION = 30
WORKER_HEART_BEAT_INTERVAL = 15

LOGDIR = "."

# Model Constants
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"

DEFAULT_TASK_TOKEN_CLASSIFY = "<task_classify>"
DEFAULT_TASK_TOKEN_DETECT = "<task_detect>"
DEFAULT_TASK_TOKEN_VQA = "<task_vqa>"
DEFAULT_TASK_TOKEN_CAPTION = "<task_caption>"

# 给它们分配一个临时的 ID (负数，避免和词表冲突，逻辑同图片 Token)
# 或者在 tokenizer 中正式添加它们（推荐后者，更稳定）
TASK_TOKENS_MAP = {
    "classify": DEFAULT_TASK_TOKEN_CLASSIFY,
    "detect": DEFAULT_TASK_TOKEN_DETECT,
    "vqa": DEFAULT_TASK_TOKEN_VQA,
    "caption": DEFAULT_TASK_TOKEN_CAPTION
}