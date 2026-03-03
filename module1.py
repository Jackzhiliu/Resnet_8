import torch
import torch.nn as nn
import my_functional as mf
import os
import torch.nn.functional as f
from helper_resnet import gain_schedule

# device and dataset-specific constants
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FOLDER_resnet = './resnet_train_log'
os.makedirs(FOLDER_resnet, exist_ok=True)
inchannel = 3
N_CLASSES = 10  # CIFAR-10

# === Core layer and model classes ===
class MyLayer:
    def __init__(self, name, paras, stride=1, padding=0, bias=False, activations=mf.my_identity):
        self.name = name
        self.weights = None
        self.param = paras
        self.shape = None
        self.pre_shape = None
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.activations = activations
        self.slope = 0.20

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size()[0], -1)

class MyResNet(nn.Module):
    def __init__(self, n_classes):
        super(MyResNet, self).__init__()
        self.layers = []
        self.no_layers = 0
        self.no_outputs = n_classes

    def add(self, layer):
        if layer.name == 'conv':
            layer.weights = nn.Conv2d(*layer.param, stride=layer.stride,
                                     padding=layer.padding, bias=layer.bias).to(device)
        elif layer.name == 'flat':
            layer.weights = Flatten()
        elif layer.name == 'pool':
            layer.weights = nn.MaxPool2d(*layer.param)
        # elif layer.name == 'adavg':
        #     layer.weights = nn.AdaptiveAvgPool2d(*layer.param)
        elif layer.name == 'adavg':
            # layer.param is e.g. [1,1] → wrap it as a single tuple argument
            output_size = tuple(layer.param)       # [1,1] → (1,1)
            layer.weights = nn.AdaptiveAvgPool2d(output_size)
        elif layer.name == 'fc':
            layer.weights = nn.Linear(*layer.param, bias=layer.bias).to(device)
        elif layer.name == 'bn':
            layer.weights = nn.BatchNorm1d(*layer.param)
        elif layer.name == 'dp':
            layer.weights = nn.Dropout(p=0.5)
        self.layers.append(layer)
        self.no_layers += 1

    def forward(self, x):

        def proj_skip(x_in, out_ch, stride1, in_ch):
            s = stride1 if isinstance(stride1, int) else int(stride1)
            if s > 1:
                x_in = x_in[:, :, ::s, ::s]
            if in_ch != out_ch:
                diff = out_ch - in_ch
                front, back = diff // 2, diff - diff // 2
                if front > 0:
                    x_in = torch.cat([x_in.new_zeros(x_in.size(0), front, x_in.size(2), x_in.size(3)), x_in], dim=1)
                if back > 0:
                    x_in = torch.cat([x_in, x_in.new_zeros(x_in.size(0), back, x_in.size(2), x_in.size(3))], dim=1)
            return x_in

        conv_count   = 0
        block_input  = None
        block_in_ch  = None
        block_stride = 1

        for layer in self.layers:
            if layer.name == 'conv':
                conv_count += 1
                is_block_conv1 = (conv_count > 1) and (conv_count % 2 == 0)
                is_block_conv2 = (conv_count > 1) and (conv_count % 2 == 1)

                if is_block_conv1:
                    block_input  = x                     # input to the odd-numbered conv in that block
                    block_in_ch  = x.shape[1]
                    block_stride = layer.stride

                z = layer.weights(x)                     # pre-activation of this conv

                if is_block_conv2:
                    skip = proj_skip(block_input, z.shape[1], block_stride, block_in_ch)
                    z = z + skip

                if layer.activations is f.leaky_relu:
                    x = f.leaky_relu(z, negative_slope=layer.slope)
                else:
                    x = layer.activations(z)

            elif layer.name == 'fc':
                x = layer.activations(layer.weights(x))
            elif layer.name in ['flat', 'pool', 'adavg', 'bn', 'dp']:
                x = layer.weights(x)
            elif layer.name == 'identity':
                x = x
        return x

    def complete_net(self, train_loader):
        # Infer shapes by running one sample through
        for X, _ in train_loader:
            x = X.float()[0:1].to(device, non_blocking=True)
            break
        for layer in self.layers:
            out = layer.weights(x) if hasattr(layer.weights, '__call__') else x
            if layer.name in ['conv', 'fc']:
                if layer.activations is f.leaky_relu:
                    x = f.leaky_relu(out, negative_slope=layer.slope)
                else:
                    x = layer.activations(out)
                layer.shape = x.shape[1:]
            elif layer.name in ['flat', 'pool', 'adavg']:
                layer.pre_shape = x.shape[1:]
                x = out
                layer.shape = x.shape[1:]
        return x

    def forward_to_layer(self, x, to_lay):
        # match the same skip logic used in forward()
        def proj_skip(x_in, out_ch, stride1, in_ch):
            s = int(stride1) if not isinstance(stride1, int) else stride1
            if s > 1:
                x_in = x_in[:, :, ::s, ::s]
            if in_ch != out_ch:
                diff = out_ch - in_ch
                front, back = diff // 2, diff - diff // 2
                if front > 0:
                    x_in = torch.cat([x_in.new_zeros(x_in.size(0), front, x_in.size(2), x_in.size(3)), x_in], dim=1)
                if back > 0:
                    x_in = torch.cat([x_in, x_in.new_zeros(x_in.size(0), back, x_in.size(2), x_in.size(3))], dim=1)
            return x_in

        conv_count   = 0
        block_input  = None
        block_in_ch  = None
        block_stride = 1

        for layer in self.layers[:to_lay]:
            if layer.name == 'conv':
                conv_count += 1
                is_block_conv1 = (conv_count > 1) and (conv_count % 2 == 0)
                is_block_conv2 = (conv_count > 1) and (conv_count % 2 == 1)

                if is_block_conv1:
                    block_input  = x
                    block_in_ch  = x.shape[1]
                    block_stride = layer.stride

                z = layer.weights(x)

                if is_block_conv2:
                    # add the identity/projection from the block input
                    skip = proj_skip(block_input, z.shape[1], block_stride, block_in_ch)
                    z = z + skip

                if layer.activations is f.leaky_relu:
                    x = f.leaky_relu(z, negative_slope=layer.slope)
                else:
                    x = layer.activations(z)
                    
            elif layer.name == 'fc':
                x = layer.activations(layer.weights(x))
            elif layer.name in ['flat', 'pool', 'adavg', 'bn', 'dp']:
                x = layer.weights(x)
            elif layer.name == 'identity':
                pass

        return x

    def get_weights(self):
        w = []
        for layer in self.layers:
            if layer.name in ['conv', 'fc']:
                w.append(layer.weights.weight.data)
            elif layer.name in ['pool', 'flat']:
                w.append(0)
        return w

    def set_weights(self, w):
        i = 0
        for layer in self.layers:
            if layer.name in ['conv', 'fc']:
                layer.weights.weight.data = w[i].to(device)
                i += 1
            elif layer.name in ['pool', 'flat']:
                i += 1

    def save_weights(self, path):
        w_list = self.get_weights()
        w_dict = {str(k): v for k, v in enumerate(w_list)}
        torch.save(w_dict, path)

    def load_weights(self, path):
        w_dict = torch.load(path)
        w_list = list(w_dict.values())
        self.set_weights(w_list)

    def get_weights_index(self, index):
        return self.layers[index].weights.weight.data

    def set_weights_index(self, w, index):
        self.layers[index].weights.weight.data = w


    def set_bias_index(self, w, index):
        self.layers[index].weights.bias = w

    def save_current_state_e2e(self, model_name,epoch, epochs,learnrate,acc_lst,two_lay=1):
        if two_lay == 0:
            weight_name = 'layer_wise'
        else:
            weight_name = 'two_layer'
        filename = FOLDER_resnet + '/'+ 'log'  + '.txt'
        # lr=gain_schedule(epochs,epoch)*learnrate
        lr =  learnrate
        print(lr)
        if not os.path.exists(filename):
            os.mknod(filename)
        with open(filename, 'a') as out:
            if two_lay:
                out.write('R' + '\t')
            else:
                out.write('L' + '\t')
            out.write('model'+str(model_name) + '\t')
            # out.write('batch' + str(batch) + '\t')
            out.write('epoch'+str(epoch) + '\t')
            out.write('lr' + str(lr) + '\t')
            # out.write('lr' + str(epoch) + '\t')
            # out.write(str(lr) + '\t')
            out.write(str(acc_lst) + '\n')

    def save_best_accu(self, model_name,epoch, acc_lst,two_lay=1):
        filename = FOLDER_resnet + '/'+ 'log_reuse_fixed_a_fulltrainset'  + '.txt'
        with open(filename, 'a') as out:
            out.write('best model'+str(model_name) + '\t')
            out.write('epoch'+str(epoch) + '\t')
            # out.write(str(lr) + '\t')
            out.write(str(acc_lst) + '\n')

    def save_current_state(self, model_name, epoch, lr, acc_lst, j_max, j_max_old, two_lay=1):
        if two_lay == 0:
            weight_name = 'layer_wise'
        else:
            weight_name = 'two_layer'
        if epoch - 2 != j_max:
            old_path = FOLDER + '/' + model_name + '_' + weight_name + '_' + str(epoch - 2)
            if os.path.exists(old_path):
                os.remove(old_path)
        if j_max_old != j_max and j_max_old != epoch - 1:
            old_path = FOLDER + '/' + model_name + '_' + weight_name + '_' + str(j_max_old)
            if os.path.exists(old_path):
                os.remove(old_path)
        path = FOLDER + '/' + model_name+'_'+ weight_name + '_' + str(epoch)
        self.save_weights(path)
        filename = FOLDER + '/' + model_name + '.txt'
        with open(filename, 'a') as out:
            if two_lay:
                out.write('R' + '\t')
            else:
                out.write('L' + '\t')
            out.write(str(epoch) + '\t')
            out.write(str(lr) + '\t')
            out.write(str(acc_lst) + '\n')

    # evaluate a fit model
    def evaluate_train(self, train_loader):
        correct_train = 0
        total_train = 0
        with torch.no_grad():
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = self(images.float())
                _, predicted = torch.max(outputs, 1)
                _, true_labels = torch.max(labels, 1)
                total_train += labels.size(0)
                correct_train += (predicted == true_labels).sum()

        print('Accuracy of the network on the 50000 training images: %d %%' % (
                100 * correct_train / total_train))
        return 100 * correct_train / total_train

    # evaluate a fit model
    def evaluate_both_e2e(self, modelnum,percentage,train_loader, test_loader):
        correct_train = 0
        total_train = 0
        with torch.no_grad():
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = self(images.float())
                _, predicted = torch.max(outputs, 1)
#                 _, true_labels = torch.max(labels, 1)
                true_labels = labels
                total_train += labels.size(0)
                correct_train += (predicted == true_labels).sum()

        # print('Accuracy of the network of',modelnum,'on the', total_train, 'training images',
        #       100 * float(correct_train) / total_train)

        correct_test = 0
        total_test = 0
        with torch.no_grad():
            # for images, labels in test_loader:
            for i, (images, labels) in enumerate(test_loader):
                # if i ==1:
                #     print(labels)
                if i >= percentage*len(test_loader):
                    # print('now is test batch', i)
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = self(images.float())
                    _, predicted = torch.max(outputs, 1)
    #                 _, true_labels = torch.max(labels, 1)
                    true_labels = labels
                    total_test += labels.size(0)
                    correct_test += (predicted == true_labels).sum()

        # print('Accuracy of the network on the', total_test, 'test images', 100 * float(correct_test) / total_test)
        return [100 * float(correct_train) / total_train, 100 * float(correct_test) / total_test]

    def evaluate_and_filter(self, dataloader, threshold=0.9):
        self.eval()
        filtered_indices = []
        predicted_labels = []
        for index, data in enumerate(dataloader):
        # for batch in dataloader:
        #     images, labels = batch
        #     print(index)
            images, labels = data
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = self(images.float())
            # probabilities = torch.nn.functional.softmax(outputs, dim=1)
            # print(labels)
            for i, prob in enumerate(outputs):

                if torch.max(prob) > threshold:
                    filtered_indices.append(index)
                    predicted_labels.append(torch.argmax(prob).item())
                    # print(index,labels,outputs,torch.argmax(prob).item())
        return filtered_indices,predicted_labels

    def evaluate_both(self, modelnum, train_loader, test_loader):
        correct_train = 0
        total_train = 0
        with torch.no_grad():
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                # print(images.shape)
                outputs = self(images.float())
                # print('output',outputs.shape)
                _, predicted = torch.max(outputs, 1)
                #                 _, true_labels = torch.max(labels, 1)
                # print('_', _)
                true_labels = labels
                total_train += labels.size(0)
                correct_train += (predicted == true_labels).sum()

        # print('Accuracy of the network of',modelnum,'on the', total_train, 'training images',
        #       100 * float(correct_train) / total_train)

        correct_test = 0
        total_test = 0
        with torch.no_grad():
            # for images, labels in test_loader:
            for i, (images, labels) in enumerate(test_loader):
                # if i ==1:
                #     print(labels)
                # if i >= percentage * len(test_loader):
                    # print('now is test batch', i)
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = self(images.float())
                    _, predicted = torch.max(outputs, 1)
                    #                 _, true_labels = torch.max(labels, 1)
                    true_labels = labels
                    total_test += labels.size(0)
                    correct_test += (predicted == true_labels).sum()

        # print('Accuracy of the network on the', total_test, 'test images', 100 * float(correct_test) / total_test)
        return [100 * float(correct_train) / total_train, 100 * float(correct_test) / total_test]

    def evaluate_val(self, modelnum, test_loader):


        correct_test = 0
        total_test = 0
        with torch.no_grad():
            # for images, labels in test_loader:
            for i, (images, labels) in enumerate(test_loader):
                # if i ==1:
                #     print(labels)
                # if i >= percentage * len(test_loader):
                # print('now is test batch', i)
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = self(images.float())
                _, predicted = torch.max(outputs, 1)
                #                 _, true_labels = torch.max(labels, 1)
                true_labels = labels
                total_test += labels.size(0)
                correct_test += (predicted == true_labels).sum()

        # print('Accuracy of the network on the', total_test, 'test images', 100 * float(correct_test) / total_test)
        return [ 100 * float(correct_test) / total_test]
        
def linear_backward(target, weight, func, nullspace=False):
    inv_f = mf.inv_fun(func)
    if not nullspace:
        # print('no nullspace --', end=' ')
        return inv_f(target) @ torch.t(torch.pinverse(weight))
    else:
        print('v random --', end=' ')
        inv_tar = inv_f(target)
        n, _ = inv_tar.size()
        _, m = weight.size()
        I = torch.eye(m).to(device)
#         print('linear backward =====================---------------')
#         print(n, m)
        v = (1 - 2*torch.rand(n,m)).to(device)
        inv_weight = torch.pinverse(weight)
        return inv_tar @ torch.t(inv_weight) + v @ torch.t(I - inv_weight @ weight)


def pool_backward_error(target, kernel=2, method='Ave'):
    if method == 'Ave':
        return torch.repeat_interleave(torch.repeat_interleave(target, kernel, dim=2), kernel, dim=3)
    return 0

# === ResNet-8 Backbone Progressive Definition (CIFAR) ===
# 7 convs total: stem + (1 block per stage × 2 conv/block)
conv_list = []
# stem
conv_list.append(('conv', [inchannel, 16, 3], 1, 1, False, f.leaky_relu))
# stage 1: 1 BasicBlock (2 convs)
conv_list.append(('conv', [16, 16, 3], 1, 1, False, f.leaky_relu))
conv_list.append(('conv', [16, 16, 3], 1, 1, False, f.leaky_relu))
# stage 2: downsample block (stride=2 on conv1)
conv_list.append(('conv', [16, 32, 3], 2, 1, False, f.leaky_relu))
conv_list.append(('conv', [32, 32, 3], 1, 1, False, f.leaky_relu))
# stage 3: downsample block (stride=2 on conv1)
conv_list.append(('conv', [32, 64, 3], 2, 1, False, f.leaky_relu))
conv_list.append(('conv', [64, 64, 3], 1, 1, False, f.leaky_relu))

assert len(conv_list) == 7


# 2) add one conv layer at a time:
def add_one_conv(model, conv_spec):
    name, params, stride, pad, bias, act = conv_spec
    model.add(MyLayer(name, params, stride, pad, bias, activations=act))

# 3) build progressive:

## original version with only last layer has gap
def make_resnet_progressive(k, train_loader):
    model = MyResNet(N_CLASSES).to(device)

    # 1) add exactly k+1 conv layers
    for idx in range(k+1):
        add_one_conv(model, conv_list[idx])

    # 2) now add a head
    if k < len(conv_list) - 1:
        # ─── intermediate model ───
        # just flatten H×W→vector, then FC
        model.add(MyLayer('flat', [], 0, 0, False))      # no pooling
        model.complete_net(train_loader)
        c,h,w = model.layers[-1].pre_shape
        feat_dim = c * h * w
        model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.sigmoid))
        # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=mf.my_identity))
        model.complete_net(train_loader)

    else:
        # ─── final model ───
        # true global‐avg → flatten → FC
        model.add(MyLayer('adavg', [1,1]))               # AdaptiveAvgPool2d((1,1))
        model.add(MyLayer('flat', [], 0, 0, False))      # now shape is (C,1,1)->(C,)
        model.complete_net(train_loader)
        c,h,w = model.layers[-1].pre_shape
        assert (h,w) == (1,1), f"expected 1×1 but got {h}×{w}"
        feat_dim = c
        model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.sigmoid))
        # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=mf.my_identity))
        model.complete_net(train_loader)

    return model

# ## remove gap
# def make_resnet_progressive(k, train_loader):
#     model = MyResNet(N_CLASSES).to(device)

#     # 1) add exactly k+1 conv layers
#     for idx in range(k+1):
#         add_one_conv(model, conv_list[idx])

#     # 2) now add a head
#     if k < len(conv_list):
#         # ─── intermediate model ───
#         # just flatten H×W→vector, then FC
#         model.add(MyLayer('flat', [], 0, 0, False))      # no pooling
#         model.complete_net(train_loader)
#         c,h,w = model.layers[-1].pre_shape
#         feat_dim = c * h * w
#         model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.sigmoid))
#         # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=mf.my_identity))
#         model.complete_net(train_loader)

#     # else:
#     #     # ─── final model ───
#     #     # true global‐avg → flatten → FC
#     #     model.add(MyLayer('adavg', [1,1]))               # AdaptiveAvgPool2d((1,1))
#     #     model.add(MyLayer('flat', [], 0, 0, False))      # now shape is (C,1,1)->(C,)
#     #     model.complete_net(train_loader)
#     #     c,h,w = model.layers[-1].pre_shape
#     #     assert (h,w) == (1,1), f"expected 1×1 but got {h}×{w}"
#     #     feat_dim = c
#     #     model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.sigmoid))
#     #     # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=mf.my_identity))
#     #     model.complete_net(train_loader)

#     return model

# ## all layer has gap with own output channels without padding
# def make_resnet_progressive(k, train_loader):
#     model = MyResNet(N_CLASSES).to(device)

#     # 1) add exactly k+1 conv layers
#     for idx in range(k+1):
#         add_one_conv(model, conv_list[idx])

#     # 2) now add a head
#     if k < len(conv_list):

#         # true global‐avg → flatten → FC
#         model.add(MyLayer('adavg', [1,1]))               # AdaptiveAvgPool2d((1,1))
#         model.add(MyLayer('flat', [], 0, 0, False))      # now shape is (C,1,1)->(C,)
#         model.complete_net(train_loader)
#         c,h,w = model.layers[-1].pre_shape
#         assert (h,w) == (1,1), f"expected 1×1 but got {h}×{w}"
#         feat_dim = c
#         model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.sigmoid))
#         # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=mf.my_identity))
#         # model.add(MyLayer('fc', [feat_dim, N_CLASSES], 0, 0, False, activations=torch.tanh))

#         model.complete_net(train_loader)

#     return model

# Define r0..r6 for ResNet-8
for idx in range(len(conv_list)):
    globals()[f'r{idx}'] = lambda loader, i=idx: make_resnet_progressive(i, loader)


