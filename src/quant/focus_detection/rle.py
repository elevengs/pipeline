import numpy as np

def encode_rle(mask: np.ndarray) -> list[int]:

    # ravel reads row-by-row
    pixels = np.asarray(mask, dtype=bool).ravel(order="C")

    # add one False to the end and beginning
    padded = np.pad(pixels, 1, constant_values=False)

    # marks where True changes to False or vice versa by comparing
    # for example, if padded is 010101010, compares 10101010 to 01010101 and will mark every
    # entry as a change
    boundaries = np.flatnonzero(padded[1:] != padded[:-1])

    # every other boundary (meaning those that start with True/1)
    starts = boundaries[::2]
    lengths = boundaries[1::2] - starts

    return np.column_stack((starts, lengths)).ravel().tolist()

# Mostly self-explanatory
def decode_rle(rle: list[int] | str, height: int, width: int) -> np.ndarray:
    if isinstance(rle, str):
        rle = [int(value) for value in rle.split("-")] if rle else []

    if height < 0 or width < 0:
        raise ValueError("height and width must be nonnegative")
    if len(rle) % 2:
        raise ValueError("RLE must contain start/length pairs")

    pixels = np.zeros(height * width, dtype=bool)
    for start, length in zip(rle[::2], rle[1::2]):
        if start < 0 or length < 0 or start + length > pixels.size:
            raise ValueError("RLE run is outside the mask bounds")
        pixels[start : start + length] = True

    return pixels.reshape((height, width), order="C")
