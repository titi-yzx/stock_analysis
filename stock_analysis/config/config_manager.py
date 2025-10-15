import os
import yaml
from typing import Any, Dict

class ConfigManager:
    """增强版配置管理类 - 支持动态配置更新和验证"""
    
    _instance = None
    
    def __init__(self, config_path="config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        self._validate_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        default_config = self._get_default_config()
        
        # 如果配置文件存在，则加载用户配置
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    user_config = yaml.safe_load(f)
                    merged_config = self._merge_configs(default_config, user_config)
                    print("配置文件加载成功")
                    return merged_config
            except Exception as e:
                print(f"加载配置文件失败: {e}，使用默认配置")
                return default_config
        else:
            # 创建默认配置文件
            try:
                os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
                with open(self.config_path, 'w', encoding='utf-8') as f:
                    yaml.dump(default_config, f, allow_unicode=True, indent=2)
                print("已创建默认配置文件")
            except Exception as e:
                print(f"创建配置文件失败: {e}")
            
            return default_config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取完整的默认配置"""
        return {
            'database': {
                'path': 'stock_management.db',
                'backup_interval': 3600,
                'max_connections': 10
            },
            'api': {
                'timeout': 30,
                'max_retries': 5,
                'retry_delay': 2,
                'request_delay': 0.5,
                'tushare_token': "your_tushare_token_here",
                'akshare_timeout': 30
            },
            'analysis': {
                'tracking_days': 30,
                'min_data_points': 20,
                'hot_industries_count': 5,
                'max_stocks_per_industry': 50,
                'pre_screen_enabled': True,
                'quick_scan_threshold': 35,
                'industry_strength_weights': {
                    '涨跌幅': 0.5,
                    '换手率': 0.3,
                    '上涨家数': 0.2
                },
                'dragon_score_threshold': 25
            },
            'pre_screen': {
                'weights': {
                    'momentum': 0.3,
                    'capital': 0.25,
                    'trend': 0.2,
                    'volatility': 0.15,
                    'relative_strength': 0.1
                },
                'max_analyze_stocks': 50
            },
            'dragon': {
                'composite_weights': {
                    'industry_rank': 0.3,
                    'capital_flow': 0.25,
                    'technical_strength': 0.25,
                    'fundamental_support': 0.1,
                    'market_sentiment': 0.1
                },
                'market_cap_thresholds': {
                    'large_cap': 1000,
                    'medium_cap': 500,
                    'small_cap': 100
                },
                'types': {
                    'space_dragon': {'weight': 0.4, 'min_score': 25},
                    'intraday_dragon': {'weight': 0.3, 'min_score': 20},
                    'steady_dragon': {'weight': 0.3, 'min_score': 15}
                }
            },
            'dragon_analysis': {
                'factor_weights': {
                    'strength': 0.3,
                    'capital': 0.25,
                    'timing': 0.2,
                    'position': 0.15,
                    'quality': 0.1
                },
                'momentum_periods': [5, 10, 20],
                'volume_threshold': 1.5
            },
            'risk_management': {
                'max_position_per_stock': 0.2,
                'max_drawdown_limit': -0.08,
                'volatility_filter': 0.05,
                'stop_loss_days': 5,
                'sentiment_multipliers': {
                    'bullish': 1.2,
                    'optimistic': 1.0,
                    'neutral': 0.8,
                    'pessimistic': 0.5,
                    'bearish': 0.3
                },
                'position_sizing': {
                    'aggressive': 0.8,
                    'moderate': 0.6,
                    'conservative': 0.4
                }
            },
            'fundamental': {
                'weights': {
                    'valuation': 0.25,
                    'profitability': 0.30,
                    'growth': 0.25,
                    'safety': 0.20
                },
                'thresholds': {
                    'min_roe': 8,
                    'max_pe': 50,
                    'max_debt_ratio': 70
                }
            },
            'technical': {
                'indicators': ['MA', 'MACD', 'RSI', 'KDJ', 'BOLL'],
                'periods': {
                    'short': 5,
                    'medium': 20,
                    'long': 60
                },
                'signal_thresholds': {
                    'rsi_overbought': 70,
                    'rsi_oversold': 30,
                    'macd_signal': 0
                }
            },
            'logging': {
                'level': 'INFO',
                'max_file_size': 10485760,
                'backup_count': 5,
                'file_path': "logs/stock_analysis.log",
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            },
            'report': {
                'output_directory': "reports",
                'performance_dashboard_path': "reports/performance_dashboard.html",
                'generate_html': True,
                'generate_pdf': False,
                'charts_theme': 'plotly_white'
            },
            'data': {
                'column_mapping': {
                    'close': ['收盘', 'close', 'Close', 'CLOSE'],
                    'open': ['开盘', 'open', 'Open', 'OPEN'],
                    'high': ['最高', 'high', 'High', 'HIGH'],
                    'low': ['最低', 'low', 'Low', 'LOW'],
                    'volume': ['成交量', 'volume', 'Volume', 'VOLUME'],
                    'turnover': ['换手率', 'turnover', 'Turnover', 'TURNOVER'],
                    'change': ['涨跌幅', 'change', 'Change', 'CHANGE', 'pct_chg']
                },
                'cache_enabled': True,
                'cache_ttl': 300,
                'data_sources': ['akshare', 'tushare']
            },
            'monitoring': {
                'real_time_enabled': False,
                'alert_threshold': 0.7,
                'check_interval': 300,
                'performance_tracking': True
            }
        }
    
    def _merge_configs(self, default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
        """深度合并默认配置和用户配置"""
        if isinstance(default, dict) and isinstance(user, dict):
            for k, v in user.items():
                if k in default:
                    if isinstance(default[k], dict) and isinstance(v, dict):
                        default[k] = self._merge_configs(default[k], v)
                    else:
                        default[k] = v
                else:
                    default[k] = v
        return default
    
    def _validate_config(self):
        """验证配置的完整性"""
        required_sections = ['database', 'api', 'analysis', 'risk_management', 'logging']
        
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"配置文件中缺少必要的配置段: {section}")
        
        # 验证API配置
        if 'tushare_token' not in self.config['api']:
            self.logger.warning("未配置tushare_token，部分功能可能受限")
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点分隔的嵌套键"""
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """设置配置值"""
        keys = key.split('.')
        config_ref = self.config
        
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        config_ref[keys[-1]] = value
    
    def save_config(self):
        """保存当前配置到文件"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, allow_unicode=True, indent=2)
            return True
        except Exception as e:
            print(f"保存配置文件失败: {e}")
            return False
    
    def update_config(self, new_config: Dict[str, Any]):
        """更新配置"""
        self.config = self._merge_configs(self.config, new_config)
        self._validate_config()
        return self.save_config()
    
    def get_all_config(self) -> Dict[str, Any]:
        """获取所有配置"""
        return self.config.copy()
    
    def reset_to_default(self):
        """重置为默认配置"""
        self.config = self._get_default_config()
        return self.save_config()
    
    @classmethod
    def get_instance(cls, config_path="config.yaml"):
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = ConfigManager(config_path)
        return cls._instance
    
    def __str__(self):
        """返回配置的字符串表示"""
        return f"ConfigManager(config_path='{self.config_path}')"