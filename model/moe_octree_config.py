class MoeOctreeConfig:
    def __init__(self,
                 occ_token_size=256,
                 output_size=255,
                 occ_embedding_dim=128,
                 octant_embedding_dim=8,
                 level_embedding_dim=8,
                 pos_embedding_dim=32,
                 pos_max_len=2 ** 18,
                 pos_base=10000.0,
                 max_octree_level=14,
                 trace_parent_num=3,
                 predict_context_len=2048,
                 refer_context_len=4096,
                 anchor_num=512,
                 attention_heads=4,
                 dim_feedforward=1024,
                 num_experts=4,
                 expert_capacity=64,
                 num_layers=2,
                 num_sparse_layers=2,
                 router_bias=False,
                 router_jitter_noise=0.01,
                 router_dtype="float32",
                 router_ignore_padding_tokens=True,
                 router_loss_coef=1.0,
                 return_router_logits=True,
                 dense_act_fn='relu',
                 dropout_rate=0.1,
                 eps=1e-6,
                 depth_expert_allocation=None):

        super(MoeOctreeConfig, self).__init__()
        self.occ_token_size = occ_token_size
        self.output_size = output_size
        self.occ_embedding_dim = occ_embedding_dim
        self.octant_embedding_dim = octant_embedding_dim
        self.level_embedding_dim = level_embedding_dim
        self.pos_embedding_dim = pos_embedding_dim
        self.d_model = (occ_embedding_dim + octant_embedding_dim + level_embedding_dim) * (
                trace_parent_num + 1) + pos_embedding_dim * 3
        self.pos_max_len = pos_max_len
        self.pos_base = pos_base
        self.max_octree_level = max_octree_level
        self.trace_parent_num = trace_parent_num
        self.predict_context_len = predict_context_len
        self.refer_context_len = refer_context_len
        self.anchor_num = anchor_num
        self.attention_heads = attention_heads
        self.num_experts = num_experts
        self.router_bias = router_bias
        self.expert_capacity = expert_capacity
        self.router_jitter_noise = router_jitter_noise
        self.router_dtype = router_dtype
        self.router_ignore_padding_tokens = router_ignore_padding_tokens
        self.router_loss_coef = router_loss_coef
        self.return_router_logits = return_router_logits
        self.dense_act_fn = dense_act_fn
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout_rate
        self.eps = eps
        self.depth_expert_allocation = depth_expert_allocation

        self.num_layers = num_layers
        self.num_sparse_layers = num_sparse_layers

        # This tells us, each how many encoder layer we'll have to set a sparse layer.
        if self.num_sparse_layers > 0:
            self.encoder_sparse_step = self.num_layers // self.num_sparse_layers
        else:
            self.encoder_sparse_step = self.num_layers  # HACK: this will create 0 sparse layers
