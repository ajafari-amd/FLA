"""Callback for logging theta/psi values from RLA2/RotatingFrameGLA layers to wandb."""

from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments


class ThetaLogCallback(TrainerCallback):
    """Callback to log average theta/psi values from GatedLinearAttention/RotatingFrameGLA layers to wandb."""
    
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        model=None,
        **kwargs,
    ):
        """Log average theta/psi values from attention layers."""
        if logs is None or model is None:
            return
        
        # Only log on the main process
        if not state.is_world_process_zero:
            return
        
        # Collect theta values from all GatedLinearAttention layers (RLA2)
        theta_values = []
        for name, module in model.named_modules():
            if hasattr(module, 'avg_theta'):
                theta_values.append(module.avg_theta)
        
        # Compute overall average if we have any values
        if theta_values:
            avg_theta = sum(theta_values) / len(theta_values)
            logs['avg_theta'] = avg_theta
            
            # Also log per-layer theta values (first 5 layers for brevity)
            for idx, theta_val in enumerate(theta_values[:5]):
                logs[f'theta_layer_{idx}'] = theta_val
        
        # Collect psi values from all RotatingFrameGLA layers
        psi_values = []
        for name, module in model.named_modules():
            if hasattr(module, 'avg_psi'):
                psi_values.append(module.avg_psi)
        
        # Compute overall average if we have any values
        if psi_values:
            avg_psi = sum(psi_values) / len(psi_values)
            logs['avg_psi'] = avg_psi
            
            # Also log per-layer psi values (first 5 layers for brevity)
            for idx, psi_val in enumerate(psi_values[:5]):
                logs[f'psi_layer_{idx}'] = psi_val

