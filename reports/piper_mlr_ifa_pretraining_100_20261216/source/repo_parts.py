"""Extracted unchanged from the user's MLR+IFA checkout. Checked against upstream main."""
from frozen import *

class OfficialGPT2Decoder(nn.Module):
    def __init__(
        self,
        embed_size: int,
        num_layers: int,
        num_heads: int,
        dropout: float = 0.1,
        max_position_embeddings: int = 32,
        vocab_size: int = None,
        train = False
    ):
        super().__init__()
        config = GPT2Config(
            n_embd=512,
            n_layer=num_layers,
            n_head=num_heads,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            n_positions=max_position_embeddings,
            vocab_size=vocab_size or 1,
            use_cache=False,
        )
        self.decoder = GPT2Model(config)
        if not train:
            for param in self.decoder.parameters():
                param.requires_grad = False

    def forward(self, x, attention_mask=None, position_ids=None):

        outputs = self.decoder(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return outputs.last_hidden_state

class GMMHead(nn.Module):
    def __init__(
        self,
        # network_kwargs
        input_size,
        output_size,
        hidden_size=1024,
        num_layers=2,
        min_std=0.0001,
        num_modes=5,
        activation="softplus",
        low_eval_noise=False,
        # loss_kwargs
        loss_coef=1.0,
    ):
        super().__init__()
        self.num_modes = num_modes
        self.output_size = output_size
        self.min_std = min_std

        if num_layers > 0:
            sizes = [input_size] + [hidden_size] * num_layers
            layers = []
            for i in range(num_layers):
                layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
            layers += [nn.Linear(sizes[-1], sizes[-1])]
            self.share = nn.Sequential(*layers)
        else:
            self.share = nn.Identity()

        self.mean_layer = nn.Linear(hidden_size, output_size * num_modes)
        self.logstd_layer = nn.Linear(hidden_size, output_size * num_modes)
        self.logits_layer = nn.Linear(hidden_size, num_modes)

        self.low_eval_noise = low_eval_noise
        self.loss_coef = loss_coef

        if activation == "softplus":
            self.actv = F.softplus
        else:
            self.actv = torch.exp     

    def forward_fn(self, x):
        # x: (B, input_size)
        share = self.share(x)
        means = self.mean_layer(share).view(-1, self.num_modes, self.output_size)
        means = torch.tanh(means)
        logits = self.logits_layer(share)

        if self.training or not self.low_eval_noise:
            logstds = self.logstd_layer(share).view(
                -1, self.num_modes, self.output_size
            )
            stds = self.actv(logstds) + self.min_std
        else:
            stds = torch.ones_like(means) * 1e-4
        return means, stds, logits

    def forward(self, x, train=True):
        
        if x.ndim == 3:
            means, scales, logits = TensorUtils.time_distributed(x, self.forward_fn)   # 把x映射为一个混合高斯分布
        elif x.ndim < 3:
            means, scales, logits = self.forward_fn(x)
        if train:
     

            compo = D.Normal(loc=means, scale=scales)
            compo = D.Independent(compo, 1)
            mix = D.Categorical(logits=logits)
            gmm = D.MixtureSameFamily(
                mixture_distribution=mix, component_distribution=compo
            )
            return gmm
        else:
            max_idx = logits.argmax(dim=-1)
            B, K, O = means.shape
            batch_idx = torch.arange(B)
            chosen_means = means[batch_idx, max_idx]  # (B, output_size)
            chosen_scales = scales[batch_idx, max_idx]
            dist = D.Normal(loc=chosen_means, scale=chosen_scales)
            dist = D.Independent(dist, 1)
            return dist


    def loss_fn(self, gmm, target, reduction="mean"):
        log_probs = gmm.log_prob(target[:,-1,:])
        loss = -log_probs
        if reduction == "mean":
            return loss.mean() * self.loss_coef
        elif reduction == "none":
            return loss * self.loss_coef
        elif reduction == "sum":
            return loss.sum() * self.loss_coef
        else:
            raise NotImplementedError

def make_linear_schedule_with_warmup(warmup_steps: int, total_steps: int):
    def lr_fn(step: int):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - step) / float(max(1, total_steps - warmup_steps))
        )
    return lr_fn
