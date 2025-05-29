from torch import nn
import torch
from models.layers.Explicit_odefunc import ODEFunc
from models.layers.Diffeq_solver import DiffeqSolver
from typing import Optional
from models.layers.tools import Air_Attrs
from models.layers.Encoder import Encoder_unk_z, Coeff_Estimator, Encoder_phy_z
from models.layers.Decoder import Conv1d_Decoder as Conv_Decoder
from models.layers.Dynamics_Funsion import GNN_Knowledge_Fusion
from models.layers.Unk_Dynamics import Unk_odefunc_ATT as Unk_odefunc
from models.layers.Embed import AirEmbedding
from models.layers.soft_losses import *
from torch.nn.modules.rnn import GRU

from utils.utils import ConfigDict, load_config

class Model(nn.Module, Air_Attrs):
    def __init__(self, args: Optional[ConfigDict] = None):
        nn.Module.__init__(self)
        Air_Attrs.__init__(self, args)
        self._logger = args.logger
        self.setting = self.get_setting(args)

        # gpu device
        self.device = torch.device("cuda:{}".format(args.GPU.gpu))

        # exchange
        self.mode = self.args.model.exchange.mode
        self.frequency = self.args.model.exchange.frequency
        self.dim_x_node = self.args.model.exchange.dim_x_node

        self.time_steps_to_predict = torch.arange(start=0, end=self.horizon + 1, step=1).float()  # horizon 1 + 24
        self.time_steps_to_predict = self.time_steps_to_predict / len(self.time_steps_to_predict)

        # phy_func
        self.knowledge = self.args.model.phy_func.knowledge
        self.phy_gnn_layers = self.args.model.phy_func.gnn_layers
        self.phy_gnn_hid_dim = self.args.model.phy_func.gnn_hid_dim  # GCN: N x D --> N x D'
        self.cheb_k = self.args.model.phy_func.cheb_k
        self.is_estimator = self.args.model.phy_func.coeff_estimator
        self.phy_enc_rnn_layers = self.args.model.phy_func.enc_rnn_layers

        self.phy_rnn_dim =self.args.model.phy_func.rnn_dim
        self.phy_input_dim = self.args.model.phy_func.input_dim
        self.phy_latent_dim = self.args.model.phy_func.latent_dim
        self.phy_atol = float(self.args.model.phy_func.odeint_atol)
        self.phy_rtol = float(self.args.model.phy_func.odeint_rtol)
        self.phy_solver = DiffeqSolver(
            method=self.args.model.phy_func.ode_method,
            device=self.device,
            odeint_atol=self.phy_atol,
            odeint_rtol=self.phy_rtol,
            adjoint=self.args.model.phy_func.adjoint
        )

        # unk_func
        self.unk_enc_rnn_layers = self.args.model.unk_func.enc_rnn_layers
        self.unk_rnn_dim =self.args.model.unk_func.rnn_dim
        self.unk_input_dim = self.args.model.unk_func.input_dim
        self.unk_latent_dim = self.args.model.unk_func.latent_dim  # Z^D_t: N x unk_latent_dim
        self.unk_n_heads = self.args.model.unk_func.n_heads        # in NODE ATT
        self.unk_d_f = self.args.model.unk_func.d_f
        self.unk_atol = float(self.args.model.unk_func.odeint_atol)
        self.unk_rtol = float(self.args.model.unk_func.odeint_rtol)
        self.unk_solver = DiffeqSolver(
            method=self.args.model.unk_func.ode_method,
            device=self.device,
            odeint_atol=self.unk_atol,
            odeint_rtol=self.unk_rtol,
            adjoint=self.args.model.unk_func.adjoint
        )

        # fusion
        self.fusion = self.args.model.fusion.enable
        self.fusion_latent_dim = self.args.model.fusion.latent_dim
        self.fusion_output_dim = self.args.model.fusion.output_dim
        self.fusion_gnn_layers = self.args.model.fusion.num_layers
        self.fusion_gnn_type = self.args.model.fusion.gnn_type

        # decoder
        self.is_decoder = self.args.model.decoder.enable

        # Adjacent Matrix
        self.adj_mx = args.adj_mx
        self.edge_index = torch.tensor(args.edge_index, dtype=torch.int32).to(self.device)
        self.edge_attr = torch.from_numpy(args.edge_attr).float().to(self.device)

        # wind mean and std
        self.wind_mean = args.data.mean_[-2:]
        self.wind_std = args.data.std_[-2:]

        self.phy_odefunc = ODEFunc(self.phy_gnn_hid_dim, self.X_dim, self.adj_mx, self.edge_index, self.edge_attr,
                                    self.cheb_k, self.num_nodes, self.device, num_layers=self.phy_gnn_layers,
                                    filter_type=self.knowledge, estimate=self.is_estimator)
        self.coeff_estimator = None
        if self.is_estimator:
            self.coeff_estimator = Coeff_Estimator(input_dim=self.input_dim,
                                                    coeff_dim=self.X_dim, num_nodes=self.num_nodes,
                                                    rnn_dim=self.phy_rnn_dim, n_layers=self.phy_enc_rnn_layers)

        self.RNN_encoder_pred = Encoder_phy_z(self.phy_input_dim, self.phy_latent_dim,
                                                  self.phy_enc_rnn_layers, self.num_nodes)

        self.encoder = Encoder_unk_z(self.unk_input_dim, self.unk_latent_dim, self.num_nodes,
                                        self.unk_rnn_dim, self.unk_enc_rnn_layers)
        self.unk_odefunc = Unk_odefunc(self.unk_latent_dim, self.num_nodes, self.unk_n_heads,
                                        self.device, self.adj_mx, self.unk_d_f)

        if self.mode == 'ode-rnn':
            if self.dim_x_node:
                self.ode_gru_phy = GRU(input_size=self.unk_latent_dim * self.num_nodes, hidden_size=self.phy_input_dim  * self.num_nodes, num_layers=1)
                self.ode_gru_unk = GRU(input_size=self.phy_input_dim * self.num_nodes, hidden_size=self.unk_latent_dim * self.num_nodes, num_layers=1)
            else:
                self.ode_gru_phy = GRU(input_size=self.unk_latent_dim, hidden_size=self.phy_input_dim, num_layers=1)
                self.ode_gru_unk = GRU(input_size=self.phy_input_dim, hidden_size=self.unk_latent_dim, num_layers=1)

        # Knowledge_Fusion
        self.gatef_fusion = GNN_Knowledge_Fusion(self.num_nodes, self.phy_latent_dim, self.unk_latent_dim,
                                                    self.fusion_output_dim, self.edge_index, self.edge_attr[:, :1],
                                                    hid_dim=self.fusion_latent_dim, gnn_type=self.fusion_gnn_type,
                                                    num_layers=self.fusion_gnn_layers)   # T x B x N*output_dim

        if self.is_decoder:
            ld = self.fusion_output_dim

            self.decoder = Conv_Decoder(latent_dim=ld,
                                        output_dim=self.X_dim,
                                        num_nodes=self.num_nodes)
        # else:
            # assert self.fusion_output_dim == self.X_dim

    def forward(self, inputs, y_embed=None):
        # (X, A)
        seq_len, batch_size = inputs.size(0), inputs.size(1)
        inputs = inputs.reshape(seq_len, batch_size, self.num_nodes, self.input_dim)  # T x B x N x D
        X = inputs[:, :, :, :self.X_dim].reshape((seq_len, batch_size, self.num_nodes * self.X_dim))  # T x B x N*X_dim
        last_X = X[-1]  # B x N*X_dim
        wind_vars = inputs[:, :, :, 4: 6]  # T x B x N x 2   wind speed and wind direction
        last_wind_vars = wind_vars[-1]  # B x N x 2

        # MOL on PDEs and solve
        alpha, beta = None, None
        if self.is_estimator:   # estimate alpha and beta
            alpha, beta = self.coeff_estimator(inputs)

        
        self.phy_odefunc.create_equation(last_wind_vars, self.wind_mean, self.wind_std, alpha, beta)
        Z0 = self.encoder(inputs)   # B x N*latent_dim

        if self.mode == 'vanilla':
            # physics dynamics
            phy_y, phy_fe = self.phy_solver.solve_every_step(self.phy_odefunc, last_X, self.time_steps_to_predict)  # T x B x N*D
            phy_y = phy_y[1:]
            phy_z = self.RNN_encoder_pred(phy_y)   # T x B x N*phy_latent_dim

            # Data-Driven Dynamics
            unk_z, unk_fe = self.unk_solver.solve_every_step(self.unk_odefunc, Z0, self.time_steps_to_predict)  # T x B x N*D
            unk_z = unk_z[1:]

        elif self.mode == 'ode-rnn':

            phys_init = last_X # B x N*X_dim
            unk_init = Z0 # B x N*latent_dim

            phy_y_lst = []
            unk_z_lst = []
            phy_y_ori_lst = []
            unk_z_ori_lst = []

            for i in range(0, len(self.time_steps_to_predict)-1, self.frequency):
                time_step = self.time_steps_to_predict[i : i+self.frequency+1]

                phy_y_raw, _ = self.phy_solver.solve(self.phy_odefunc, phys_init, time_step) # (1+frequency) x B x N*D_phy
                unk_z_raw, _ = self.unk_solver.solve(self.unk_odefunc, unk_init, time_step) # (1+frequency) x B x N*D_unk

                if self.dim_x_node:
                    _, phy_y_i = self.ode_gru_phy(unk_z_raw[-1].unsqueeze(0), phy_y_raw[-1].unsqueeze(0)) # output: 1 x B x N*D_phy
                    _, unk_z_i = self.ode_gru_unk(phy_y_raw[-1].unsqueeze(0), unk_z_raw[-1].unsqueeze(0)) # output: 1 x B x N*D_unk
                    phy_y_i = phy_y_i[0]
                    unk_z_i = unk_z_i[0]

                else:
                    phy_y_reshape = phy_y_raw[-1].reshape(1, batch_size*self.num_nodes, self.phy_input_dim) # 1 x B*N x D_phy
                    unk_z_reshape = unk_z_raw[-1].reshape(1, batch_size*self.num_nodes, self.unk_latent_dim) # 1 x B*N x D_unk
                    _, phy_y_i = self.ode_gru_phy(unk_z_reshape, phy_y_reshape) # output: 1 x B*N x D_phy
                    _, unk_z_i = self.ode_gru_unk(phy_y_reshape, unk_z_reshape) # output: 1 x B*N x D_unk


                    # phy_y_reshape = phy_y_raw[1:].reshape(self.frequency, batch_size*self.num_nodes, self.phy_input_dim) # freq x B*N x D_phy
                    # unk_z_reshape = unk_z_raw[1:].reshape(self.frequency, batch_size*self.num_nodes, self.unk_latent_dim) # freq x B*N x D_unk
                    # _, phy_y_i = self.ode_gru_phy(unk_z_reshape, phy_y_reshape[-1].unsqueeze(0)) # output: 1 x B*N x D_phy
                    # _, unk_z_i = self.ode_gru_unk(phy_y_reshape, unk_z_reshape[-1].unsqueeze(0)) # output: 1 x B*N x D_unk
                
                    phy_y_i = phy_y_i[0].reshape(batch_size, self.num_nodes*self.phy_input_dim) # B x N*D_phy
                    unk_z_i = unk_z_i[0].reshape(batch_size, self.num_nodes*self.unk_latent_dim) # B x N*D_unk

                phys_init = phy_y_i   # B x N*D_phy
                unk_init = unk_z_i   # B x N*D_phy
                
                for j in range(1, self.frequency):
                    phy_y_lst.append(phy_y_raw[j])
                    unk_z_lst.append(unk_z_raw[j])
                    
                if self.args.model.exchange.resnet:
                    phy_y_lst.append(phy_y_i + phy_y_raw[1])
                    unk_z_lst.append(unk_z_i + unk_z_raw[1])
                    
                else:
                    phy_y_lst.append(phy_y_i)
                    unk_z_lst.append(unk_z_i)

                phy_y_ori_lst.append(phy_y_raw[-1])
                unk_z_ori_lst.append(unk_z_raw[-1])

            phy_y = torch.stack(phy_y_lst, dim=0)
            phy_z = self.RNN_encoder_pred(phy_y)
            unk_z = torch.stack(unk_z_lst, dim=0)
            phy_fe = (0, 0)
            unk_fe = (0, 0)

        else:
            raise NotImplementedError("This method is not implemented")


        # Dynamics Fusion
        if self.fusion: 
            self.loss_CL = None
            assert self.unk_latent_dim == self.phy_latent_dim
            self.loss_CL = temporal_alignment(phy_z, unk_z, self.num_nodes, self.unk_latent_dim)
            self.loss_limbo = limbo_alignment(phy_y_lst,phy_z, unk_z_lst, phy_y_ori_lst, unk_z_ori_lst, self.frequency, self.num_nodes, self.unk_latent_dim, self.RNN_encoder_pred)
            Z = self.gatef_fusion(phy_z, unk_z)   # T x B x N x latent_dim
            if self.is_decoder:
                self.pred_y = self.decoder(Z)
            else:
                self.pred_y = Z
        else:
            self.pred_y = phy_y

        return self.pred_y, phy_fe + unk_fe


    def get_setting(self, args):
        setting = 'LIMBO_{}--{}_lr{}_loss{}-{}_cl-coeff_{}_bs{}_ft{}_sl{}_pl{}_Phy{}_Unk{}_Fusion{}_des_{}-{}'.format(
            args.model.phy_func.knowledge,
            args.data.data_name + "_" + args.data.interval,
            args.train.lr,
            f"{int(args.model.loss.cl_loss)}{int(args.model.loss.pred_loss)}",
            args.model.loss.criterion,
            args.model.loss.cl_coeff,
            args.data.batch_size,
            args.model.input_dim,
            args.model.seq_len,
            args.model.horizon,

            f"{args.model.phy_func.enc_rnn_layers}-" \
            f"{args.model.phy_func.rnn_dim}-"\
            f"{args.model.phy_func.latent_dim}-"\
            f"{args.model.phy_func.gnn_hid_dim}-"\
            f"{args.model.phy_func.gnn_layers}",

            f"{args.model.unk_func.enc_rnn_layers}-"\
            f"{args.model.unk_func.rnn_dim}-"\
            f"{args.model.unk_func.latent_dim}-"\
            f"{args.model.unk_func.n_heads}",

            f"{args.model.fusion.latent_dim}-"\
            f"{args.model.fusion.output_dim}-"\
            f"{args.model.fusion.num_layers}-",

            args.des,
            args.exp_idx
        )
        if len(self._logger.handlers) == 0:
            print('Setting: ', setting)
        else:
            self._logger.info(setting)
        return setting
