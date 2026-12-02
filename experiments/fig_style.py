"""One definition of the figure palette, shared by every plotting script.

Elsevier asks that figures be readable in greyscale. The palette this project
started with did not satisfy that: its four colours had relative luminances of
0.106, 0.140, 0.147 and 0.155, so the worst pair differed by 0.007 and the
series collapsed into one mid-grey when printed in black and white. Hue alone
was carrying identity.

The replacement is spread along the luminance axis as well as around the hue
wheel, so a reader can tell the series apart in greyscale, and a reader with a
colour-vision deficiency can tell them apart in colour:

    worst greyscale luminance gap   0.096   (was 0.007)
    worst CVD separation            dE 19.0 (protan), over the three series
                                    that share a chart
    worst normal-vision separation  dE 31.4

GOLD is the exception: against RED it separates by only dE 7.6 under deuteranopia,
which is inside the band that is acceptable only alongside a second encoding. It
appears in one diagram, where every element is directly labelled, and never in a
line chart.

Identity is never carried by colour alone in any case: every line also has its
own marker and dash pattern, which is what survives a photocopier.
"""

# categorical series, in fixed order; never cycled, never reassigned by rank
BLUE = '#143059'     # relative luminance 0.030
RED = '#c0392b'      #                    0.143
GREEN = '#8fbf6a'    #                    0.441
GREY = '#9e9e9e'     #                    0.342  - reference lines, not a series
GOLD = '#a8801f'     #                    0.239  - fifth slot, used only in Fig. 1

SERIES = (BLUE, RED, GREEN, GOLD)

# secondary encoding, so identity never depends on colour
MARKERS = ('o', 's', '^', 'D', 'v')
DASHES = ('-', '--', '-.', ':', (0, (3, 1, 1, 1)))

RC = {
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
    'axes.grid': True, 'grid.alpha': .3, 'grid.linewidth': .5,
    'axes.axisbelow': True,
    # Elsevier's floor is 300 dpi for line art; 600 leaves headroom for the
    # reduction to a single column width.
    'figure.dpi': 300, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
}


def relative_luminance(hex_colour):
    h = hex_colour.lstrip('#')
    ch = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in ch]
    return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]


def check_greyscale(colours=SERIES + (GREY,), floor=0.08):
    """Fail loudly rather than ship a figure that is unreadable in print."""
    import itertools
    worst = min(abs(relative_luminance(a) - relative_luminance(b))
                for a, b in itertools.combinations(colours, 2))
    if worst < floor:
        raise AssertionError(
            f'greyscale separation {worst:.3f} is below the {floor} floor; '
            'two series would print as the same grey')
    return worst


if __name__ == '__main__':
    print(f'worst greyscale gap: {check_greyscale():.3f}')
    for n, c in (('BLUE', BLUE), ('RED', RED), ('GREEN', GREEN),
                 ('GOLD', GOLD), ('GREY', GREY)):
        print(f'  {n:<6}{c}  luminance {relative_luminance(c):.3f}')
