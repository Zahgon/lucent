"""
Original work by ProGamerGov at
https://github.com/ProGamerGov/neural-dream/blob/master/neural_dream/helper_layers.py

The MIT License (MIT)

Copyright (c) 2020 ProGamerGov

Copyright (c) 2015 Justin Johnson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditionLayer(nn.Module):
    def forward(self, t_1, t_2):
        pass


class MaxPool2dLayer(nn.Module):
    def forward(self, tensor, kernel_size=(3, 3), stride=(1, 1),
                padding=0, ceil_mode=False):
        pass


class PadLayer(nn.Module):
    def forward(self, tensor, padding=(1, 1, 1, 1), value=None):
        pass


class ReluLayer(nn.Module):
    def forward(self, tensor):
        pass


class RedirectedReLU(torch.autograd.Function):
    """
    A workaround when there is no gradient flow from an initial random input
    See https://github.com/tensorflow/lucid/blob/master/lucid/misc/redirected_relu_grad.py
    Note: this means that the gradient is technically "wrong"
    TODO: the original Lucid library has a more sophisticated way of doing this
    """
    @staticmethod
    def forward(ctx, input_tensor):
        pass
    @staticmethod
    def backward(ctx, grad_output):
        pass


class RedirectedReluLayer(nn.Module):
    def forward(self, tensor):
        pass


class SoftMaxLayer(nn.Module):
    def forward(self, tensor, dim=1):
        pass


class DropoutLayer(nn.Module):
    def forward(self, tensor, p=0.4000000059604645, training=False, inplace=True):
        pass


class CatLayer(nn.Module):
    def forward(self, tensor_list, dim=1):
        pass


class LocalResponseNormLayer(nn.Module):
    def forward(self, tensor, size=5, alpha=9.999999747378752e-05, beta=0.75, k=1.0):
        pass


class AVGPoolLayer(nn.Module):
    def forward(self, tensor, kernel_size=(7, 7), stride=(1, 1), padding=(0,),
                ceil_mode=False, count_include_pad=False):
        pass
