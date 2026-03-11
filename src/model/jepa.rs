/// JEPA Model
///
/// Orchestrates:
///   1. Context encoder (student, gets gradients)
///   2. Target encoder (teacher, updated via EMA)
///   3. Predictor (bridges context→target, gets gradients)

use burn::prelude::*;
use burn::module::Param;
use crate::model::vit::{ViT, ViTConfig, ViTInitConfig};

#[derive(Debug, Clone)]
pub struct JepaConfig {
    pub encoder_config: ViTConfig,
    pub predictor_embed_dim: usize,
    pub predictor_depth: usize,
    pub ema_tau: f64,
    pub ema_tau_end: f64,
}

impl JepaConfig {
    pub fn nano() -> Self {
        JepaConfig {
            encoder_config: ViTConfig::nano(),
            predictor_embed_dim: 32,
            predictor_depth: 2,
            ema_tau: 0.996,
            ema_tau_end: 0.9999,
        }
    }

    pub fn num_patches(&self) -> usize {
        self.encoder_config.num_patches()
    }

    pub fn embed_dim(&self) -> usize {
        self.encoder_config.embed_dim
    }
}

/// JepaModel — burn Module containing the three networks
/// JepaConfig is NOT a module field (it's plain data), stored separately.
#[derive(Module, Debug)]
pub struct JepaModel<B: Backend> {
    pub context_encoder: ViT<B>,
    pub target_encoder: ViT<B>,
    pub predictor: ViT<B>,
    pub mask_token: Param<Tensor<B, 1>>,
    #[module(skip)]
    pub predictor_embed_dim: usize,
    #[module(skip)]
    pub encoder_embed_dim: usize,
    #[module(skip)]
    pub num_patches: usize,
}

impl JepaConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> JepaModel<B> {
        let context_encoder: ViT<B> = ViTInitConfig {
            vit: self.encoder_config.clone(),
            output_dim: None,
        }
        .init(device);

        let target_encoder: ViT<B> = ViTInitConfig {
            vit: self.encoder_config.clone(),
            output_dim: None,
        }
        .init(device);

        let predictor_vit_config = ViTConfig {
            embed_dim: self.predictor_embed_dim,
            depth: self.predictor_depth,
            num_heads: (self.predictor_embed_dim / 16).max(1),
            ..self.encoder_config.clone()
        };

        let predictor: ViT<B> = ViTInitConfig {
            vit: predictor_vit_config,
            output_dim: Some(self.encoder_config.embed_dim),
        }
        .init(device);

        let mask_token = Param::from_tensor(Tensor::random(
            [self.predictor_embed_dim],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));

        JepaModel {
            context_encoder,
            target_encoder,
            predictor,
            mask_token,
            predictor_embed_dim: self.predictor_embed_dim,
            encoder_embed_dim: self.encoder_config.embed_dim,
            num_patches: self.encoder_config.num_patches(),
        }
    }
}

impl<B: Backend> JepaModel<B> {
    pub fn encode_context(
        &self,
        images: Tensor<B, 4>,
        context_indices: &[usize],
    ) -> Tensor<B, 3> {
        self.context_encoder.forward_masked(images, context_indices)
    }

    pub fn encode_target(&self, images: Tensor<B, 4>) -> Tensor<B, 3> {
        self.target_encoder.forward_all(images)
    }

    /// Predict target embeddings from context embeddings + mask tokens
    pub fn predict(
        &self,
        context_emb: Tensor<B, 3>,
        target_indices: &[usize],
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let [batch, n_ctx, enc_dim] = context_emb.dims();
        let n_tgt = target_indices.len();
        let pred_dim = self.predictor_embed_dim;

        // Project context to predictor dimension
        let ctx_proj = if pred_dim <= enc_dim {
            context_emb.slice([0..batch, 0..n_ctx, 0..pred_dim])
        } else {
            let pad = Tensor::zeros([batch, n_ctx, pred_dim - enc_dim], device);
            Tensor::cat(vec![context_emb, pad], 2)
        };

        // Build mask tokens with positional info
        let pos_embeds = self.predictor.pos_embed.val();
        let mask_tok = self.mask_token.val();
        let mut mask_tokens_list = Vec::with_capacity(n_tgt);

        for &tgt_idx in target_indices {
            let pos = pos_embeds.clone().slice([tgt_idx..tgt_idx + 1, 0..pred_dim]);
            let mt = mask_tok.clone().unsqueeze::<2>() + pos; // [1, pred_dim]
            let mt = mt.expand([batch, pred_dim]).unsqueeze_dim(1); // [B, 1, pred_dim]
            mask_tokens_list.push(mt);
        }

        let mask_tokens = Tensor::cat(mask_tokens_list, 1); // [B, n_tgt, pred_dim]
        let predictor_input = Tensor::cat(vec![ctx_proj, mask_tokens], 1);

        let predictor_out = self.predictor.transformer.forward(predictor_input);
        let predictor_out = self.predictor.norm.forward(predictor_out);
        let predicted = predictor_out.slice([0..batch, n_ctx..n_ctx + n_tgt, 0..pred_dim]);

        match &self.predictor.proj {
            Some(proj) => proj.forward(predicted),
            None => {
                if pred_dim >= enc_dim {
                    predicted.slice([0..batch, 0..n_tgt, 0..enc_dim])
                } else {
                    let pad = Tensor::zeros([batch, n_tgt, enc_dim - pred_dim], device);
                    Tensor::cat(vec![predicted, pad], 2)
                }
            }
        }
    }
}
