# Put your reusable functions here.
# You can copy functions from previous labs and tutorials.

from typing import Dict, List
import json
import torch
import time
import os
from pathlib import Path
import copy
import torch.nn as nn
import torch.nn.utils.prune as prune
from tqdm import tqdm

def get_device():
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device

def prune_layer_output_channels(model, prune_rate):
    conv_to_prune = []
    linear_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            conv_to_prune.append((module, 'weight'))
        elif isinstance(module, nn.Linear):
            linear_to_prune.append((module, 'weight'))
    # skip last conv layer
    linear_to_prune = linear_to_prune[:-1]
    # Prune output channels
    layers_to_prune=conv_to_prune+linear_to_prune
    for module, _ in layers_to_prune:
        if isinstance(module, nn.Conv2d):
            print(f'Pruning {module} with prune rate {prune_rate}')
            num_output_channels = module.out_channels
            num_channels_to_prune = int(prune_rate * num_output_channels)
            prune.ln_structured(module, name="weight", amount=num_channels_to_prune,
                                n=float('-inf'), dim=0)
            prune.remove(module, 'weight')
        elif isinstance(module, nn.Linear):
            print(f'Pruning {module} with prune rate {prune_rate}')
            num_output_channels = module.out_features
            num_channels_to_prune = int(prune_rate * num_output_channels)
            prune.ln_structured(module, name="weight", amount=num_channels_to_prune,
                                n=float('-inf'), dim=0)
            prune.remove(module, 'weight')
    return model

def evaluate_model(model, dataloader, tag, device=torch.device("cpu"), debug_mode=False):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    total_elements_in_loader = len(dataloader.dataset)
    start_time = time.time()
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            if debug_mode:
                if i > 2:
                    break
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type):
                outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            elapsed_time = time.time() - start_time
            percent_completed = (i + 1) / len(dataloader) * 100
            estimated_time_remaining = elapsed_time / (i + 1) * (len(dataloader) - (i + 1))
            if i % 100 == 0:
                print(f'\nProgress: {percent_completed:.2f}%, Accuracy: {100 * correct / total:.2f}%, Estimated time remaining: {estimated_time_remaining:.2f} seconds')
            print(f'Progress: {percent_completed:.2f}%, Accuracy: {100 * correct / total:.2f}%, Estimated time remaining: {estimated_time_remaining:.2f} seconds', end='\r')

    if device == torch.device("cuda"):
        torch.cuda.synchronize()
    elif device == torch.device("mps"):
        torch.mps.synchronize()
    
    accuracy = 100 * correct / total
    print(f'\n{tag} Accuracy: {accuracy:.2f}%')

    return accuracy

def validate_model_v1(model, dataloader, device="cpu", n=None, debug_mode=False):
    model.eval()

    if debug_mode:
        n = 25

    # Move model to device (CPU or GPU)
    # One time to amortize data movement
    dev = torch.device(device)
    model.to(dev)


    # Iterate over data stopping early if n is set
    for i, (inputs, labels) in enumerate(dataloader):

        if (n is not None and i*len(labels) >= n):

          break
        # Send inputs to device
        inputs = inputs.to(dev)
        labels = labels.to(dev)

        model(inputs)
    return None

def benchmark_inference_v3(model, dataloader, n=None, trials=5, warmup=10, device="cpu", tag="Model", debug_mode=False):
    """ n = Number of inferences, trials = number of trials, warmup = number of warmup trials, device="cpu" or "cuda" """
    if debug_mode:
        trials = 1
        warmup = 1

    total_time = 0
    for i in range(warmup):
        print(f'Warmup {i + 1} ', end='\r')
        validate_model_v1(model, dataloader, n=n, device=device, debug_mode=debug_mode)

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    start = time.time()
    for i in range(trials):
        print(f'Running Trial {i + 1} ', end='\r')
        validate_model_v1(model, dataloader, device=device, n=n, debug_mode=debug_mode)


    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    end = time.time()
    trial_time = end - start
    total_time += trial_time
    avg_time = total_time / trials
    print(f'{tag} Average Inference Time: {avg_time:.4f} seconds')
    return (avg_time) # TODO Return inference time in seconds

def model_stats(model, metric_keys={"size": {"enabled": True, "unit": "MB"}, "num_params": {"enabled": True, "unit": "auto"}}, tag="Model"):
    stats = {}
    if metric_keys["size"]["enabled"]:
        stats["size"] = model_size(model, metric_keys["size"]["unit"])
    if metric_keys["num_params"]["enabled"]:
        stats["num_params"] = model_num_params(model, metric_keys["num_params"]["unit"])

    print(f"{tag} Size: {stats['size']:.2f} {metric_keys['size']['unit']}")
    print(f"{tag} Number of Parameters: {stats['num_params']:.2f} {metric_keys['num_params']['unit']}")
    return stats

def model_sparsity(model):
    total = 0
    non_zero = 0
    total_features = 0
    non_zero_features = 0
    total_classifiers = 0
    non_zero_classifiers = 0

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            total += module.weight.nelement()
            non_zero += module.weight.nonzero().size(0)
            if isinstance(module, torch.nn.Conv2d):
                total_features += module.weight.nelement()
                non_zero_features += module.weight.nonzero().size(0)
            elif isinstance(module, torch.nn.Linear):
                total_classifiers += module.weight.nelement()
                non_zero_classifiers += module.weight.nonzero().size(0)

    sparsity = (1 - non_zero / total) * 100
    sparsity_features = (1 - non_zero_features / total_features) * 100
    sparsity_classifiers = (1 - non_zero_classifiers / total_classifiers) * 100

    print(f"Overall Sparsity: {sparsity:.2f}%")
    print(f"Features Sparsity: {sparsity_features:.2f}%")
    print(f"Classifiers Sparsity: {sparsity_classifiers:.2f}%")

    return sparsity

def model_size(model, unit="MB"):
    if unit == "MB":
        return sum(p.numel() * p.element_size() for p in model.parameters())  / 1024 / 1024
    elif unit == "KB":
        return sum(p.numel() * p.element_size() for p in model.parameters())  / 1024
    elif unit == "B":
        return sum(p.numel() * p.element_size() for p in model.parameters())
    else:
        raise ValueError("Invalid unit")
    
def model_num_params(model, unit="auto"):
    if unit == "auto":
        return sum(p.numel() for p in model.parameters())
    elif unit == "K":
        return sum(p.numel() for p in model.parameters()) / 1000
    elif unit == "M":
        return sum(p.numel() for p in model.parameters()) / 1000000
    else:
        raise ValueError("Invalid unit")


def save_model(model, path):
    try:
        # Ensure the directory exists
        directory = os.path.dirname(path)
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        # Save the model state dictionary
        torch.save(model, path)
        print(f"Model saved successfully at {path}")
    except Exception as e:
        print(f"An error occurred while saving the model: {e}")


##################################################################################################################################################################################

# model type enum
class ModelType:
    GLOBAL = "global"
    LAYER = "layer"
    CHANNEL = "channel"
    HARDENED = "hardened"
    ORIGINAL = "original"
    ITERATIVE = "iterative"

# define a model info object
class ModelInfo:
    def __init__(self, accuracy, stats, run_time, model_path, prune_rate, model_type):
        self.accuracy: float = accuracy
        self.stats: dict = stats
        self.run_time: float = run_time
        self.model_path: Path = model_path
        self.prune_rate: int = prune_rate
        self.model_type: ModelType = model_type

    def save_model_info(self, path = './model_info/model_info.json'):
        try:
            # Ensure the directory exists
            directory = os.path.dirname(path)
            if not os.path.exists(directory):
                os.makedirs(directory)
            
            # Save the model info
            info = {
                "accuracy": self.accuracy,
                "stats": self.stats,
                "run_time": self.run_time,
                "model_path": str(self.model_path),
                "prune_rate": self.prune_rate,
                "model_type": self.model_type
            }
            with open(path, 'w') as f:
                json.dump(info, f, indent=4)
            print(f"Model info saved successfully at {path}")
        except Exception as e:
            print(f"An error occurred while saving the model info: {e}")

    def load_model_info(self, path = "./model_info/model_info.json"):
        try:
            # Load the model info
            with open(path, 'r') as f:
                info = json.load(f)
                self.accuracy = info["accuracy"]
                self.stats = info["stats"]
                self.run_time = info["run_time"]
                self.model_path = Path(info["model_path"])
                self.prune_rate = info["prune_rate"]
                self.model_type = info["model_type"]
            print(f"Model info loaded successfully from {path}")
        except Exception as e:
            print(f"An error occurred while loading the model info: {e}")

    def __str__(self):
        return f"ModelInfo(accuracy={self.accuracy}, stats={self.stats}, run_time={self.run_time}, model_path={self.model_path}, prune_rate={self.prune_rate}, model_type={self.model_type})"
    
    def __repr__(self):
        return f"ModelInfo(accuracy={self.accuracy}, stats={self.stats}, run_time={self.run_time}, model_path={self.model_path}, prune_rate={self.prune_rate}, model_type={self.model_type})"
    
    def __eq__(self, other):
        if not isinstance(other, ModelInfo):
            return False
        return self.accuracy == other.accuracy and self.stats == other.stats and self.run_time == other.run_time and self.model_path == other.model_path and self.prune_rate == other.prune_rate and self.model_type == other.model_type
    
    def __ne__(self, other):
        return not self.__eq__(other)
    
    def __hash__(self):
        return hash((self.accuracy, self.stats, self.run_time, self.model_path, self.prune_rate, self.model_type))


############************************************####################

def train_model(
    model, criterion, optimizer, train_loader, val_loader,
    epochs=20, display_step=5, lr_scheduler=None, device='cuda',
    sparsity_threshold=0.0, verbose=True
):
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    for epoch in range(epochs):
        model.train()
        train_loss, num_data = 0.0, 0

         # ----- forward and backward --------
        with tqdm(train_loader, desc=f"Training epoch {epoch+1}/{epochs}: ", leave=False) as progress_bar:
            for X_batch, y_batch in progress_bar:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                y_pred = model(X_batch).squeeze()

                if isinstance(criterion, nn.CrossEntropyLoss):
                    loss = criterion(y_pred, y_batch)
                else:
                    raise ValueError('Unsupported criterion!!')

                loss.backward()
                optimizer.step()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                train_loss += loss.item()
                num_data += X_batch.shape[0]

                progress_bar.set_postfix(
                    loss=train_loss/num_data,
                    sparsity=f"{count_nonzero_weights(model, threshold=sparsity_threshold)[-1]:.2f}%"
                )

        # ------ average training loss ----------
        train_loss = train_loss / num_data
        history['train_loss'].append(train_loss)

        # ------ validate model on train and validation set -----------
        if ((epoch+1)%display_step==0 or epoch==0):
            val_acc = validate_model(
                model, dataloader=val_loader, verbose=False, measure_acc=True, device=device
            )
            train_acc = validate_model(
                model, dataloader=train_loader, verbose=False, measure_acc=True, device=device
            )

            history['val_loss'].append(val_acc)
            history['train_acc'].append(train_acc)
            for param_group in optimizer.param_groups:
                lr = param_group['lr']
            
            # ----- display the result -------------
            if verbose:
              print(f"Epoch {epoch+1}/{epochs}| Train Loss: {train_loss:.4f}| "
                    f"Train Acc: {train_acc:.4f}| Val Acc: {val_acc:.4f}| learning rate = {lr}")

    return history
# validate accuracy
def validate_model(model, dataloader, device="cpu", n=None, verbose=False, measure_acc=True):
    model.eval()
    running_corrects, total = 0, 0

    dev = torch.device(device)
    model.to(device)
    
    for i, (inputs, labels) in enumerate(dataloader):
        if (n is not None and i >= n):
            break
        inputs = inputs.to(dev)
        labels = labels.to(dev)

        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        if measure_acc:
            running_corrects += torch.sum(predicted == labels.data)
            total += inputs.size()[0]      

            if verbose:
                if i % 200 == 199:
                    acc = 100 * running_corrects.double() / total
                    print(f'[{i + 1}] {acc:.4f}%')

    return (100 * running_corrects.double() / total).item() if measure_acc else None



# estimate sparsity
def count_nonzero_weights(model, threshold=0.0):
    """
    Counts the number of non-zero weights in model, calculate model sparsity
    """
    nonzero_count = 0
    total_count = 0

    for name, module in model.named_modules():
          if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
              nonzero_count += torch.sum(torch.abs(module.weight) > threshold).item()
              nonzero_count += torch.sum(torch.abs(module.bias) > threshold).item()
              total_count += (module.weight.numel() + module.bias.numel())

    sparsity = (1 - nonzero_count / total_count)*100
    return nonzero_count, total_count, sparsity

def compress_layer(layer, removed_in_channel=[], removed_out_channel=[]):
    """
    Compress layer by removing with zero channels 
    Work for nn.Conv2d and nn.Linear 
    """
    assert isinstance(layer, torch.nn.Conv2d) or isinstance(layer, torch.nn.Linear)
    
    device, dtype = layer.weight.device, layer.weight.dtype
    old_weight = layer.weight
    old_bias = layer.bias

    remaning_out_channel = [i for i in range(layer.weight.shape[0]) if i not in removed_out_channel]
    remaning_in_channel = [i for i in range(layer.weight.shape[1]) if i not in removed_in_channel]
    
    if isinstance(layer, torch.nn.Conv2d):
        new_layer = torch.nn.Conv2d(
            in_channels=len(remaning_in_channel),
            out_channels=len(remaning_out_channel),
            kernel_size=(layer.weight.shape[2], layer.weight.shape[3]),
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups,
            bias=(layer.bias is not None),
            padding_mode=layer.padding_mode,
            device=device, 
            dtype=dtype
        )
        new_weight = old_weight[remaning_out_channel, :, :, :][:, remaning_in_channel, :, :]
        new_bias = old_bias[remaning_out_channel]
        
    elif isinstance(layer, torch.nn.Linear):
        new_layer = torch.nn.Linear(
            in_features=len(remaning_in_channel),
            out_features=len(remaning_out_channel),
            bias=(layer.bias is not None),
            device=device, 
            dtype=dtype
        )
        new_weight = old_weight[remaning_out_channel, :][:, remaning_in_channel]
        new_bias = old_bias[remaning_out_channel]

    new_layer.weight.data.copy_(new_weight)
    new_layer.bias.data.copy_(new_bias)   
    return new_layer


def get_prunable_layers(model):
    """
    Identify pruned Conv2D and Linear layers in the model.
    """
    conv_layers, linear_layers = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Conv2d):
            conv_layers.append((name, layer))
        elif isinstance(layer, torch.nn.Linear):
            linear_layers.append((name, layer))
    return conv_layers, linear_layers


def update_model_layer(model, layer_name, new_layer):
    """
    Replace a layer in the model with a new compressed layer.
    """
    parent_module = dict(model.named_modules())[layer_name.rsplit('.', 1)[0]] if '.' in layer_name else model
    layer_key = layer_name.split('.')[-1]
    setattr(parent_module, layer_key, new_layer)


def compress_pruned_model(model, dummy_data, device = 'cpu'):
    """
    Compress a pruned model by removing channels (weights) that have been set to zero.
    """
    model = copy.deepcopy(model).to(device)
    dummy_data = dummy_data.to(device)
    
    last_conv_output = model.features(dummy_data)

    pruned_conv2d_layers, pruned_linear_layers = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Conv2d):
            pruned_conv2d_layers.append((name, layer))
        elif isinstance(layer, torch.nn.Linear):
            pruned_linear_layers.append((name, layer))
    conv2d_layers, linear_layers = get_prunable_layers(model)
    # last_conv_output = partial_forward(conv2d_layers, dummy_data)

    removed_in_channel = []
    for name, layer in conv2d_layers:
        last_conv_bias = layer.weight.data[:, 0, 0, 0] if layer.bias is not None else None
        removed_out_channel = torch.all(layer.weight.data == 0, dim=(1, 2, 3)).nonzero(as_tuple=True)[0]
        new_layer = compress_layer(layer, removed_in_channel, removed_out_channel)

        update_model_layer(model, name, new_layer)

        removed_in_channel = removed_out_channel
    
    if last_conv_bias is not None:
        
        masked_last_conv_output = last_conv_bias.view(1, -1, 1, 1) * torch.ones_like(last_conv_output, device=device)
    else:
        masked_last_conv_output = last_conv_output

    removed_in_channel = (masked_last_conv_output[0, :, :, :].reshape(-1) == 0).nonzero(as_tuple=True)[0]
    

    for name, layer in linear_layers:
        removed_out_channel = torch.all(layer.weight.data == 0, dim=1).nonzero(as_tuple=True)[0]
        new_layer = compress_layer(layer, removed_in_channel, removed_out_channel)

        update_model_layer(model, name, new_layer)

        removed_in_channel = removed_out_channel

    return model

def load_model(model_path, map_location='cpu'):
    try:
        model = torch.load(model_path, map_location=map_location)
        print(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        return None