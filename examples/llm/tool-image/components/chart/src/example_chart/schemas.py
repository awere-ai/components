import awere_sdk as sdk


@sdk.schema(id="awere-ai.example-chart.config", version="1.0")
class Config(sdk.Struct):
    include_image: bool = True
