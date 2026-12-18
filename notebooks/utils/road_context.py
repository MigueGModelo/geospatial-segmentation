import pandas as pd
import matplotlib.pyplot as plt

import pyogrio
import pyproj
import shapely
import geopandas as gpd


POLYGON_TYPES = {"Polygon", "MultiPolygon"}


def _polygonal_part(geom):
    if geom.geom_type in POLYGON_TYPES:
        return geom
    
    parts = [
        g for g in getattr(geom, "geoms", [])
        if g.geom_type in POLYGON_TYPES
    ]

    return shapely.union_all(parts) if parts else None


class RoadContext:
    
    def __init__(
        self,
        uri:str,
        crs:str,
        layer_config:dict,
        polygon:gpd.GeoDataFrame = None
    ):
        self.uri = uri
        self.target_crs = crs
        self.layer_config = layer_config
        
        self.roads = None
        self.lineal_barrier = None
        self.polygon_barrier = None
        self.road_connector = None
        self.urban_reference = None

        self.gpkg_layers = None
        self.polygon = self._prepare_polygon(polygon)

    
    def validate_layers(self):
        # Validaciones de compatibilidad con GPKG
        for name, layers in self.layer_config.items():
            self._validate_group(name, layers)

        gpkg_layers = {c for c in gpd.list_layers(self.uri).name}
        CONTEXT_LAYERS = {e for v in self.layer_config.values() for e in v}
        
        if not CONTEXT_LAYERS.issubset(gpkg_layers):
            prompt = f"{CONTEXT_LAYERS - gpkg_layers} not in gpkg"
            raise ValueError(prompt)
        
        self.gpkg_layers = gpkg_layers
        return self.gpkg_layers


    @staticmethod
    def _validate_group(name:str, layers):
        # Una cadena suelta se iteraría carácter por carácter
        if not isinstance(layers, (list, tuple, set)) or not all(
            isinstance(layer, str) for layer in layers
        ):
            prompt = f"layer_config['{name}'] must be a list of layer names, "
            prompt += f"got {layers!r}"
            raise ValueError(prompt)


    def _prepare_polygon(self, polygon:gpd.GeoDataFrame):
        if polygon is None:
            return None
        
        polygon = (
            polygon
            .to_crs(self.target_crs)
            .filter(items=["geometry"]))
        polygon = self._clean_geometries(polygon)
        
        # make_valid puede devolver GeometryCollection; solo se conserva la parte poligonal
        polygon = polygon.set_geometry(
            polygon.geometry.apply(_polygonal_part), crs=polygon.crs)
        polygon = polygon[~polygon.geometry.isna()]
        
        if polygon.empty:
            raise ValueError("polygon has no valid polygonal geometries")
        
        return polygon


    @staticmethod
    def _clean_geometries(gdf:gpd.GeoDataFrame):
        gdf = gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty].copy()
        
        invalid = ~gdf.geometry.is_valid
        if invalid.any():
            # "structure" conserva la dimensión original (polígonos siguen siendo polígonos)
            gdf.loc[invalid, gdf.geometry.name] = gdf.geometry[invalid].make_valid(
                method="structure", keep_collapsed=False)
            gdf = gdf[~gdf.geometry.is_empty]
        
        return gdf

    
    def _get_native_crs(self, layer:str):
        crs = pyogrio.read_info(self.uri, layer=layer)["crs"]
        return pyproj.CRS.from_user_input(crs) if crs else None


    def _load_gpkg_layer(self, layer:str):

        if self.gpkg_layers is None:
            self.validate_layers()

        if self.polygon is not None:
            
            _native_crs = self._get_native_crs(layer=layer)
            _polygon = (
                self.polygon
                if _native_crs == self.polygon.crs
                else self.polygon.to_crs(_native_crs)
            )
            gdf = gpd.read_file(
                filename=self.uri,
                layer=layer,
                bbox=tuple(_polygon.total_bounds)
            )
            gdf = self._clean_geometries(gdf)
            gdf = (
                gpd.clip(gdf, _polygon, keep_geom_type=True)
                .to_crs(crs=self.target_crs)
            )
            
        else:
            gdf = gpd.read_file(
                filename=self.uri,
                layer=layer,)
            gdf = self._clean_geometries(gdf).to_crs(crs=self.target_crs)

        return gdf

    
    def load_layers(self, layer_type:str, layer_name:str=None,):

        layer_types = [# Same as data objects in class
            "roads","lineal_barrier","polygon_barrier",
            "road_connector","urban_reference"
        ]

        if layer_type is None:
            raise ValueError("layer_type must be specified")
        if layer_type not in layer_types:
            raise ValueError(f"layer_type must be one of {layer_types}")

        if layer_name is None:
            layer_name = layer_type

        if layer_name not in self.layer_config.keys():
            prompt = f"'{layer_name}' not in layer configuration. "
            prompt += f"Found keys are: {list(self.layer_config.keys())}"

            raise ValueError(prompt)

        if self.gpkg_layers is None:
            self.validate_layers()

        # Revalida el grupo por si layer_config cambió después de validate_layers
        self._validate_group(layer_name, self.layer_config[layer_name])
        missing = set(self.layer_config[layer_name]) - self.gpkg_layers
        if missing:
            raise ValueError(f"{missing} not in gpkg")

        gdfs = []
        for layer in self.layer_config[layer_name]:
            gdf = (
                self._load_gpkg_layer(layer=layer)
                .assign(layer_name = layer)
            )
            gdfs.append(gdf)
        
        gdfs = (
            pd.concat(gdfs, ignore_index=True) if gdfs
            else gpd.GeoDataFrame(
                {"layer_name": []},
                geometry=[],
                crs=self.target_crs
            )
        )

        # Seguro porque layer_type ya se validó contra layer_types
        setattr(self, layer_type, gdfs)
        
        return gdfs


    def plot_road_context(self, road_hierarchy:dict[str,float]=None):
        # Especificaciones de figura
        fig, ax = plt.subplots(figsize=(15,15))

        if self.polygon is not None:
            self.polygon.plot(
                facecolor="none",
                edgecolor="black",
                linewidth=1.5,
                alpha=0.5,
                label="polygon",
                ax=ax)

        self._plot_roads(ax, road_hierarchy)
        self._plot_lineal_barrier(ax)
        self._plot_road_connector(ax)
        self._plot_polygon_barrier(ax)
        self._plot_urban_reference(ax)
        
        ax.legend(ncols=4, bbox_to_anchor=(0.5, 0), loc='lower center')

        return fig


    def _plot_roads(self, ax, road_hierarchy:dict[str,float]=None):
        if road_hierarchy:
            
            cmap = plt.get_cmap("okabe_ito")

            # Elementos de visualización
            zorder = 0
            for layer_name, lw in road_hierarchy.items():
                
                (
                    self
                    .roads
                    .query("layer_name == @layer_name")
                    .plot(
                        linestyle="-",
                        linewidth=1.1 if lw is None else lw,
                        color=cmap(zorder),
                        alpha=0.4 if zorder == 0 else 1.0,
                        zorder=zorder,
                        label=f"roads:{layer_name}",
                        ax=ax
                    )
                )
            
                zorder += 1

            return ax

        else:
            self.roads.plot(ax=ax, label="roads")
        
            return ax


    def _plot_lineal_barrier(self, ax):
        k = 0
        cmap = plt.get_cmap("Set1")
        for layer_name in self.layer_config["lineal_barrier"]:
            (
                self
                .lineal_barrier
                .query("layer_name == @layer_name")
                .plot(
                    linestyle="--",
                    linewidth=2,
                    color=cmap(k),
                    label=f"lb:{layer_name}",
                    ax=ax
                )
            )
            k += 1
        return ax

    def _plot_road_connector(self, ax):
        return self.road_connector.plot(
            linestyle="-",
            linewidth=2,
            color="tab:red",
            label="road_connector",
            ax=ax
        )

    def _plot_polygon_barrier(self, ax):
        return self.polygon_barrier.plot(
            color="green",
            alpha=0.25,
            label="pol_barrier",
            ax=ax
        )

    def _plot_urban_reference(self, ax):
        return self.urban_reference.plot(
            color="#eba434",
            alpha=0.25,
            label="urban_reference",
            ax=ax
        )
