import torch
import torch.nn as nn

FPS = 50
GRAVITY_SCALE = 7.52
MAIN_SCALE = 3.53
THETA_SCALE = -0.276   # negative = sign flipped
SIDE_X_SCALE = -1.454  # negative = sign flipped

class LunarLanderDynamics(nn.Module):
    def __init__(self,
                 main_engine_power: float = 13.0,
                 side_engine_power: float = 0.6,
                 gravity: float = 10.0,
                 learnable: bool = False):
        super().__init__()
        params = dict(
            main_engine_power=main_engine_power,
            side_engine_power=side_engine_power,
            gravity=gravity
        )
        for name, val in params.items():
            t = torch.tensor(float(val))
            if learnable:
                setattr(self, name, nn.Parameter(t))
            else:
                self.register_buffer(name, t)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        z: (B, 6) - [x, y, x_dot, y_dot, theta, theta_dot] normalized
        a: (B, 2) - continuous [main_throttle, side_throttle] in [-1,1]
        """
        x, y, x_dot, y_dot, theta, theta_dot = z.unbind(dim=1)

        main_throttle = torch.clamp(a[:, 0], 0.0, 1.0)
        side_throttle = a[:, 1]

        tip_x = torch.sin(theta)
        tip_y = torch.cos(theta)
        side_x = -torch.cos(theta)

        # Main engine
        x_dot_new = x_dot - tip_x * self.main_engine_power * main_throttle / FPS / MAIN_SCALE
        y_dot_new = y_dot + tip_y * self.main_engine_power * main_throttle / FPS / MAIN_SCALE

        # Side engine
        x_dot_new = x_dot_new + side_x * self.side_engine_power * side_throttle / FPS / SIDE_X_SCALE
        theta_dot_new = theta_dot + self.side_engine_power * side_throttle / FPS / THETA_SCALE

        # Gravity
        y_dot_new = y_dot_new - self.gravity / FPS / GRAVITY_SCALE

        # Position update
        x_new = x + x_dot_new / FPS
        y_new = y + y_dot_new / FPS
        theta_new = theta + theta_dot_new / FPS

        return torch.stack([x_new, y_new, x_dot_new, y_dot_new,
                            theta_new, theta_dot_new], dim=1)
