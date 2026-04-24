# Slightly modified from original Lucid library

# Copyright 2018 The Lucid Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Methods for displaying images from Numpy arrays."""

from __future__ import absolute_import, division, print_function

# from io import BytesIO
import base64
from string import Template
import numpy as np
import IPython.display

from lucent.misc.io.serialize_array import serialize_array, array_to_jsbuffer
from lucent.misc.io.collapse_channels import collapse_channels


# create logger with module name, e.g. lucid.misc.io.showing
# log = logging.getLogger(__name__)


def _display_html(html_str):
    IPython.display.display(IPython.display.HTML(html_str))


def _image_url(array, fmt='png', mode="data", quality=90, domain=None):
    """Create a data URL representing an image from a PIL.Image.

    Args:
        image: a numpy array
        mode: presently only supports "data" for data URL

    Returns:
        URL representing image
    """
    supported_modes = ("data")
    if mode not in supported_modes:
        message = "Unsupported mode '%s', should be one of '%s'."
        raise ValueError(message, mode, supported_modes)

    image_data = serialize_array(array, fmt=fmt, quality=quality, domain=domain)
    base64_byte_string = base64.b64encode(image_data).decode('ascii')
    return "data:image/" + fmt.upper() + ";base64," + base64_byte_string


# public functions

def _image_html(array, width=None, domain=None, fmt='png'):
    url = _image_url(array, domain=domain, fmt=fmt)
    style = "image-rendering: pixelated;"
    if width is not None:
        style += "width: {width}px;".format(width=width)
    return """<img src="{url}" style="{style}">""".format(url=url, style=style)


def image(array, domain=None, width=None, fmt='png'):
    """Display an image.

    Args:
        array: NumPy array representing the image
        fmt: Image format e.g. png, jpeg
        domain: Domain of pixel values, inferred from min & max values if None
        width: width of output image, scaled using nearest neighbor interpolation.
            size unchanged if None
    """

    _display_html(
        _image_html(array, width=width, domain=domain, fmt=fmt)
    )


def images(arrays, labels=None, domain=None, width=None):
    """Display a list of images with optional labels.

    Args:
        arrays: A list of NumPy arrays representing images
        labels: A list of strings to label each image.
            Defaults to show index if None
        domain: Domain of pixel values, inferred from min & max values if None
        width: width of output image, scaled using nearest neighbor interpolation.
            size unchanged if None
    """

    string = '<div style="display: flex; flex-direction: row;">'
    for i, array in enumerate(arrays):
        label = labels[i] if labels is not None else i
        img_html = _image_html(array, width=width, domain=domain)
        string += """<div style="margin-right:10px; margin-top: 4px;">
                            {label} <br/>
                            {img_html}
                        </div>""".format(label=label, img_html=img_html)
    string += "</div>"
    _display_html(string)


def show(thing, domain=(0, 1), **kwargs):
    """Display a numpy array without having to specify what it represents.

    This module will attempt to infer how to display your tensor based on its
    rank, shape and dtype. rank 4 tensors will be displayed as image grids, rank
    2 and 3 tensors as images.

    For tensors of rank 3 or 4, the innermost dimension is interpreted as channel.
    Depending on the size of that dimension, different types of images will be
    generated:

        shp[-1]
            = 1  --  Black and white image.
            = 2  --  See >4
            = 3  --  RGB image.
            = 4  --  RGBA image.
            > 4  --  Collapse into an RGB image.
                             If all positive: each dimension gets an evenly spaced hue.
                             If pos and neg: each dimension gets two hues
                                    (180 degrees apart) for positive and negative.

    Common optional arguments:

        domain: range values can be between, for displaying normal images
            None  = infer domain with heuristics
            (a,b) = clip values to be between a (min) and b (max).

        w: width of displayed images
            None  = display 1 pixel per value
            int   = display n pixels per value (often used for small images)

        labels: if displaying multiple objects, label for each object.
            None  = label with index
            []    = no labels
            [...] = label with corresponding list item

    """
    def collapse_if_needed(arr):
        channels = arr.shape[-1]
        if channels not in [1, 3, 4]:
            # log.debug("Collapsing %s channels into 3 RGB channels." % K)
            return collapse_channels(arr)
        return arr

    if isinstance(thing, np.ndarray):
        rank = len(thing.shape)

        if rank in [3, 4]:
            thing = collapse_if_needed(thing)

        if rank == 4:
            # log.debug("Show is assuming rank 4 tensor to be a list of images.")
            images(thing, domain=domain, **kwargs)
        elif rank in (2, 3):
            # log.debug("Show is assuming rank 2 or 3 tensor to be an image.")
            image(thing, domain=domain, **kwargs)
        else:
            # log.warning("Show only supports numpy arrays of rank 2-4. Using repr().")
            print(repr(thing))
    elif isinstance(thing, (list, tuple)):
        # log.debug("Show is assuming list or tuple to be a collection of images.")

        if isinstance(thing[0], np.ndarray) and len(thing[0].shape) == 3:
            thing = [collapse_if_needed(t) for t in thing]

        images(thing, domain=domain, **kwargs)
    else:
        # log.warning("Show only supports numpy arrays so far. Using repr().")
        print(repr(thing))


def textured_mesh(mesh, texture, background='0xffffff'):
    pass


def animate_sequence(sequence, domain=(0, 1), fmt='png'):
    pass
