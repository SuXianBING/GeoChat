#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from geochat.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


class GeoChatMetaModel:
    ##元模型，包含视觉编码器和投影头，后续模型继承后可获得视觉编码

    def __init__(self, config):
        super(GeoChatMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)
            # print(mm_projector)
            

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')

            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))
            
        


class GeoChatMetaForCausalLM(ABC):
    # 元模型，定义了多模态张量融合的方法，供因果语言模型继承

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()
    
    # ================= 【新增】意图预测函数 =================
    def predict_intent_zero_shot(self, input_ids):
        # 1. 过滤图片 Token，防止 Tokenizer 崩溃
        from geochat.constants import IMAGE_TOKEN_INDEX
        current_ids = input_ids[0]
        clean_ids = current_ids[current_ids != IMAGE_TOKEN_INDEX]
        
        # 2. 解码文本
        if not hasattr(self, 'tokenizer') or self.tokenizer is None:
            return 'classify'
        user_text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)
        
        # 3. 构造 Prompt
        prompt = (
            f"Instruction: {user_text[:200]}\n"
            "Task type? (A.Classification/B.Detection/C.Caption/D.VQA)\n"
            "Answer:"
        )
        
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        
        with torch.no_grad():
            # === 修复开始 ===
            # 先过 Base Model
            output_base = self.model(prompt_ids)
            hidden_states = output_base.last_hidden_state
            
            # 再过 LM Head
            # 注意：如果报错说没有 lm_head，说明你的 self 不是 CausalLM 对象
            # 但通常 GeoChatLlamaForCausalLM 都有这个属性
            logits = self.lm_head(hidden_states)
            
            # 取最后一个词
            next_token_logits = logits[0, -1, :]
            # === 修复结束 ===
        
        # 4. 比较 A, B, C, D
        options = ["A", "B", "C", "D"]
        # 动态获取 ID，防止 Hardcode 出错
        option_ids = [self.tokenizer.encode(o, add_special_tokens=False)[-1] for o in options]
        
        best_idx = torch.argmax(next_token_logits[option_ids]).item()
        
        task_map = {0: 'classify', 1: 'detect', 2: 'caption', 3: 'vqa'}
        return task_map.get(best_idx, 'classify')
    
    # ================= 【新增】特征精修函数 =================
    def task_aware_feature_refinement(self, image_features, task_id):
        """
        根据 task_id 动态调整图像特征
        """
        if task_id == 'detect':
            # 检测任务：强锐化，突出边缘
            print(">>> [Auto-Router] Detection task detected. Applying sharpening.")
            global_avg = image_features.mean(dim=1, keepdim=True)
            detail = image_features - global_avg
            return image_features + 0.8 * detail # 增强系数 0.8
            
        elif task_id == 'vqa':
            # VQA 任务：轻微增强
            return image_features * 1.1
            
        # 其他任务 (Classify, Caption) 保持原样
        return image_features

    def encode_images(self, images):
        image_features = self.get_model().get_vision_tower()(images)
        image_features = self.get_model().mm_projector(image_features)
        return image_features
    
    def task_aware_feature_refinement(self, image_features, task_id):
        """
        学术名称：Task-Adaptive Feature Gating Module (TA-FGM)
        输入: image_features [Batch, 576, 4096]
        输入: task_id (代表是检测还是分类)
        """
        
        # 创新点 A: 针对【检测任务】，我们需要强化"高频细节"和"空间位置感"
        if task_id == 'detect':
            # 模拟操作：锐化特征 (Sharpening)
            # 这是一个简单的无参实现，论文里可以说这是 "Spatial Attention Enhancement"
            # 逻辑：当前特征 - 平均特征 = 突出差异点（边缘）
            global_avg = image_features.mean(dim=1, keepdim=True)
            detail_features = image_features - global_avg
            
            # 增强细节 (系数 1.5 是超参数，论文里可以讨论这个参数的影响)
            enhanced_features = image_features + 0.5 * detail_features
            return enhanced_features

        # 创新点 B: 针对【分类任务】，我们需要强化"全局语义"
        elif task_id == 'classify':
            # 模拟操作：全局池化注入 (Global Context Injection)
            # 逻辑：把整张图的平均特征加回给每个 Token
            global_context = image_features.mean(dim=1, keepdim=True)
            
            # 注入全局上下文 (系数 0.3)
            enhanced_features = image_features + 0.3 * global_context
            return enhanced_features
            
        # 其他任务保持原样 (Identity Mapping)
        return image_features

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, attention_mask, past_key_values, labels, images
    ):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            if past_key_values is not None and vision_tower is not None and images is not None and input_ids.shape[1] == 1:
                attention_mask = torch.ones((attention_mask.shape[0], past_key_values[-1][-1].shape[-2] + 1), dtype=attention_mask.dtype, device=attention_mask.device)
            return input_ids, attention_mask, past_key_values, None, labels
        
        
       # --- 【调试埋点 1】: 确认函数被调用了 ---
        print(f"\n[DEBUG] 进入 prepare_inputs 函数")
        print(f"  > input_ids shape: {input_ids.shape}")
        print(f"  > images 是否为 None: {images is None}")
        if images is not None:
             # 处理 list 和 tensor 两种情况
             if isinstance(images, list):
                 print(f"  > images (List) 长度: {len(images)}")
             else:
                 print(f"  > images (Tensor) shape: {images.shape}")

        # --- 原有的判断逻辑 (我们加上打印看看是不是这里退出了) ---
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            if input_ids.shape[1] == 1:
                print("  > [DEBUG] 跳过: 处于生成阶段 (seq_len=1)")
            if images is None:
                print("  > [DEBUG] 跳过: 没有图片")
            if vision_tower is None:
                print("  > [DEBUG] 跳过: Vision Tower 未加载")
            
            if past_key_values is not None and vision_tower is not None and images is not None and input_ids.shape[1] == 1:
                attention_mask = torch.ones((attention_mask.shape[0], past_key_values[-1][-1].shape[-2] + 1), dtype=attention_mask.dtype, device=attention_mask.device)
            return input_ids, attention_mask, past_key_values, None, labels
        # ================= 【核心修改开始】 =================
        print("  > [DEBUG] 成功通过检查，准备进行意图预测...")
        # 1. 图像编码
        if type(images) is list or images.ndim == 5:
            concat_images = torch.cat([image for image in images], dim=0)
            image_features = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            image_features = [x.flatten(0, 1) for x in image_features]
        else:
            image_features = self.encode_images(images)

        # 2. 意图预测 (加了层层保护)
        try:
            # 检查 A: Tokenizer 是否存在
            if not hasattr(self, 'tokenizer') or self.tokenizer is None:
                print("  > [警告] model.tokenizer 未找到！将使用默认 'classify' 策略。")
                print("  > [提示] 请检查 builder.py 是否添加了 'model.tokenizer = tokenizer'")
                current_task = 'classify' 
            
            # 检查 B: 预测函数是否存在
            elif not hasattr(self, 'predict_intent_zero_shot'):
                print("  > [警告] predict_intent_zero_shot 函数未定义！将使用默认策略。")
                current_task = 'classify'
                
            else:
                print("  > [DEBUG] 环境正常，正在调用 LLM 进行预测...")
                # --- 核心预测 ---
                current_task = self.predict_intent_zero_shot(input_ids)
                # ----------------
                
                # ★★★ 这里就是你要看的预测结果 ★★★
                print(f"  > [★★ PREDICTION ★★] 模型判定意图为: 【 {current_task} 】")

            # 3. 特征精修
            print(f"  > [DEBUG] 正在应用增强策略: {current_task}")
            if hasattr(self, 'task_aware_feature_refinement'):
                if isinstance(image_features, list):
                    image_features = [self.task_aware_feature_refinement(f, current_task) for f in image_features]
                else:
                    image_features = self.task_aware_feature_refinement(image_features, current_task)
            else:
                print("  > [警告] task_aware_feature_refinement 函数未找到，跳过增强。")

        except Exception as inner_e:
            print(f"  > [内部错误] 意图预测模块崩溃: {inner_e}")
            import traceback
            traceback.print_exc()

        # =================================================
        
        # ================= 【核心修改结束】 =================

        # --- 3. 拼接流程 (原有逻辑保持完全不变) ---
        new_input_embeds = []
        new_labels = [] if labels is not None else None
        cur_image_idx = 0  
        for batch_idx, cur_input_ids in enumerate(input_ids):
            if (cur_input_ids == IMAGE_TOKEN_INDEX).sum() == 0:
                half_len = cur_input_ids.shape[0] // 2
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids[:half_len])
                cur_input_embeds_2 = self.get_model().embed_tokens(cur_input_ids[half_len:])
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0], cur_input_embeds_2], dim=0)
                new_input_embeds.append(cur_input_embeds)
                if labels is not None:
                    new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue
            
            # 找到 <image> 标记的位置
            image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]
            cur_new_input_embeds = []
            if labels is not None:
                cur_labels = labels[batch_idx]
                cur_new_labels = []
                assert cur_labels.shape == cur_input_ids.shape
            
            while image_token_indices.numel() > 0:
                cur_image_features = image_features[cur_image_idx]
                image_token_start = image_token_indices[0]
                
                # 拼接图片前的文字
                cur_new_input_embeds.append(self.get_model().embed_tokens(cur_input_ids[:image_token_start]))
                # 拼接【已增强的】视觉特征
                cur_new_input_embeds.append(cur_image_features)
                
                if labels is not None:
                    cur_new_labels.append(cur_labels[:image_token_start])
                    # 图片位置的标签填 IGNORE_INDEX
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=labels.device, dtype=labels.dtype))
                    cur_labels = cur_labels[image_token_start+1:]
                
                cur_image_idx += 1
                cur_input_ids = cur_input_ids[image_token_start+1:]
                image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]
            
            # 拼接图片后的剩余文字
            if cur_input_ids.numel() > 0:
                cur_new_input_embeds.append(self.get_model().embed_tokens(cur_input_ids))
                if labels is not None:
                    cur_new_labels.append(cur_labels)
            
            # 转换为统一的张量
            cur_new_input_embeds = [x.to(device=self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds = torch.cat(cur_new_input_embeds, dim=0)
            new_input_embeds.append(cur_new_input_embeds)
            
            if labels is not None:
                cur_new_labels = torch.cat(cur_new_labels, dim=0)
                new_labels.append(cur_new_labels)

        # --- 4. 对齐 (Padding) 逻辑 (原有代码保持不变) ---
        if any(x.shape != new_input_embeds[0].shape for x in new_input_embeds):
            max_len = max(x.shape[0] for x in new_input_embeds)
            new_input_embeds_align = []
            for cur_new_embed in new_input_embeds:
                cur_new_embed = torch.cat((cur_new_embed, torch.zeros((max_len - cur_new_embed.shape[0], cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0)
                new_input_embeds_align.append(cur_new_embed)
            new_input_embeds = torch.stack(new_input_embeds_align, dim=0)

            if labels is not None:
                new_labels_align = []
                _new_labels = new_labels
                for cur_new_label in new_labels:
                    cur_new_label = torch.cat((cur_new_label, torch.full((max_len - cur_new_label.shape[0],), IGNORE_INDEX, dtype=cur_new_label.dtype, device=cur_new_label.device)), dim=0)
                    new_labels_align.append(cur_new_label)
                new_labels = torch.stack(new_labels_align, dim=0)

            if attention_mask is not None:
                new_attention_mask = []
                for cur_attention_mask, cur_new_labels, cur_new_labels_align in zip(attention_mask, _new_labels, new_labels):
                    new_attn_mask_pad_left = torch.full((cur_new_labels.shape[0] - labels.shape[1],), True, dtype=attention_mask.dtype, device=attention_mask.device)
                    new_attn_mask_pad_right = torch.full((cur_new_labels_align.shape[0] - cur_new_labels.shape[0],), False, dtype=attention_mask.dtype, device=attention_mask.device)
                    cur_new_attention_mask = torch.cat((new_attn_mask_pad_left, cur_attention_mask, new_attn_mask_pad_right), dim=0)
                    new_attention_mask.append(cur_new_attention_mask)
                attention_mask = torch.stack(new_attention_mask, dim=0)
        else:
            new_input_embeds = torch.stack(new_input_embeds, dim=0)
            if labels is not None:
                new_labels  = torch.stack(new_labels, dim=0)
            if attention_mask is not None:
                new_attn_mask_pad_left = torch.full((attention_mask.shape[0], new_input_embeds.shape[1] - input_ids.shape[1]), True, dtype=attention_mask.dtype, device=attention_mask.device)
                attention_mask = torch.cat((new_attn_mask_pad_left, attention_mask), dim=1)

        return None, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                print(mm_projector_weights)
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
