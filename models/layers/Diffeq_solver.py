import time
import torch

class DiffeqSolver:
    def __init__(self, method, device, odeint_rtol=1e-5,
                 odeint_atol=1e-5, adjoint=False):
        self.ode_method = method
        if adjoint:
            from torchdiffeq import odeint_adjoint as odeint
        else:
            from torchdiffeq import odeint
        self.odeint = odeint
        self.device = device
        self.rtol = odeint_rtol
        self.atol = odeint_atol

    def solve(self, odefunc, first_point, time_steps_to_pred):
        """
        Decoder the trajectory through the ODE Solver.
        :param time_steps_to_pred: horizon
        :param first_point: (batch_size, num_nodes * latent_dim)
        :return: pred_y: # shape (horizon, n_traj_samples, batch_size, self.num_nodes * self.output_dim)
        """
        start_time = time.time()
        odefunc.nfe = 0
        first_point = first_point.to(self.device)
        time_steps_to_pred = time_steps_to_pred.to(self.device)
        pred_y = self.odeint(odefunc,
                             first_point,
                             time_steps_to_pred,
                             rtol=self.rtol,
                             atol=self.atol,
                             method=self.ode_method)
        # pred_y: (seq_len + 1[first point]) x B x N*D
        time_fe = time.time() - start_time

        return pred_y, (odefunc.nfe, time_fe)

    def solve_every_step(self, odefunc, first_point, time_steps_to_pred):
        """
        Solve the ODE one time step at a time.
        :param time_steps_to_pred: horizon
        :param first_point: (batch_size, num_nodes * latent_dim)
        :return: pred_y: # shape (horizon, n_traj_samples, batch_size, self.num_nodes * self.output_dim)
        """
        start_time = time.time()
        odefunc.nfe = 0
        first_point = first_point.to(self.device)
        time_steps_to_pred = time_steps_to_pred.to(self.device)

        pred_y = [first_point]

        for i in range(len(time_steps_to_pred)-1):
            t0 = time_steps_to_pred[i]
            t1 = time_steps_to_pred[i + 1]
            y_t1 = self.odeint(odefunc, first_point, torch.tensor([t0, t1]).to(self.device), 
                            rtol=self.rtol, atol=self.atol, method=self.ode_method)
            pred_y.append(y_t1[1])  # Append the solution at t1
            first_point = y_t1[1]  # Update initial condition for the next step

        pred_y = torch.stack(pred_y, dim=0)
        time_fe = time.time() - start_time

        return pred_y, (odefunc.nfe, time_fe)
