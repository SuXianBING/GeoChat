# GeoChat 模型路径配置指南

## 问题分析

您遇到的问题是GeoChat项目在启动时正在下载模型文件，但您已经下载了geochat-7B模型。主要原因是模型路径配置问题。

## 解决方案

### 1. 修改模型路径

需要修改 `workspace/GeoChat/geochat_demo.py` 文件中的第26行，将默认模型路径指向您已下载的模型目录：

```python
parser.add_argument("--model-path", type=str, default="/root/workspace/geochat-7B")
```

### 2. 启动命令

修改完成后，使用以下命令启动项目：

```bash
cd /root/workspace/GeoChat
/root/miniconda3/envs/geochat/bin/python geochat_demo.py
```

或者使用参数指定模型路径：

```bash
cd /root/workspace/GeoChat
/root/miniconda3/envs/geochat/bin/python geochat_demo.py --model-path /root/workspace/geochat-7B
```

## 警告信息解释

1. **pkg_resources is deprecated**:
   - 这是一个依赖库的警告，不影响功能
   - 建议更新setuptools到较新版本以消除此警告

2. **resume_download is deprecated**:
   - 这是Hugging Face库的警告，表示下载功能已更新
   - 不影响模型加载和使用

3. **模型下载进度条**:
   - 如果模型路径配置正确，应该不会出现下载进度条
   - 如果仍然出现，可能是模型文件不完整或缺少某些组件

## 模型文件检查

确保 `/root/workspace/geochat-7B` 目录包含以下必要文件：
- config.json
- pytorch_model-*.bin (模型权重文件)
- tokenizer.model
- tokenizer_config.json
- special_tokens_map.json
- generation_config.json

## 可能的额外问题

如果修改路径后仍然出现下载问题，可能是因为：

1. **模型配置文件中的路径引用问题**：
   - 在 `/root/workspace/geochat-7B/config.json` 文件中，第2行包含一个无效路径：
   ```json
   "_name_or_path": "/share/data/drive_3/kartik/llava-v1.5-7b"
   ```
   - 这个路径不存在，可能导致程序尝试重新下载基础模型

2. **视觉编码器模型下载**：
   - 配置文件第25行指定了视觉编码器：`"mm_vision_tower": "openai/clip-vit-large-patch14-336"`
   - 这可能导致程序自动下载CLIP视觉模型

3. **模型缺少视觉编码器相关文件**
4. **缓存目录权限问题**

## 完整解决方案

### 1. 修改模型路径
修改 `workspace/GeoChat/geochat_demo.py` 文件中的第26行，确保模型路径正确。

### 2. 修复配置文件（可选）
如果问题持续，可以尝试修改 `/root/workspace/geochat-7B/config.json` 文件中的 `_name_or_path` 字段，将其指向有效路径或当前模型目录。

### 3. 允许视觉编码器下载
视觉编码器（CLIP模型）的下载是正常的，因为这是模型运行所必需的组件。首次运行时会自动下载并缓存。

## 下一步操作

1. 修改模型路径
2. 重新启动项目
3. 如果仍有问题，检查模型文件完整性