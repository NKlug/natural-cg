colors = palette(:default)
method_plot_options = Dict(
    "geomCG" => Dict(
        "color" => colors[1],
        "marker" => :circle
    ),
    "naGD" => Dict(
        "color" => colors[4],
        "marker" => :star5
    ),
    "naCG" => Dict(
        "color" => colors[2],
        "marker" => :diamond
    ),
    "CNG" => Dict(
        "color" => colors[3],
        "marker" => :utriangle
    ),
    "QnaCG" => Dict(
        "color" => colors[3],
        "marker" => :utriangle
    ),
    "naHB" => Dict(
        "color" => colors[6],
        "marker" => :square
    ),
    "RCG" => Dict(
        "color" => colors[9],
        "marker" => :dtriangle
    )
)