import socket
from enum import Enum
from ..config import CONFIG, ConfigException

class ServoPriority(Enum):
    HIGH = 0
    MEDIUM = 1
    LOW = 2

class ServoCamera:
    """
    Класс для управления сервоприводом камеры.
    """
    def __init__(self):
        """
        Инициализирует объект ServoCamera.
        Проверяет, поддерживает ли текущий борт сервомоторы камеры.

        Raises:
            ValueError: Если борт не поддерживает сервомоторы камеры.
        """
        if CONFIG.get("servo"):
            self.__servo_socket = "/tmp/servo.sock"
        else:
            raise ValueError("Данный борт не поддерживает сервомоторы")
        
    def set_angle(self, angle: float, priority: ServoPriority = ServoPriority.LOW):
        """
        Устанавливает угол поворота сервопривода камеры.

        Args:
            angle (float): Угол в градусах, должен быть в диапазоне от min до max.
            priority (ServoPriority): Приоритет команды сервопривода (HIGH, MEDIUM, LOW).

        Returns:
            bool: True, если команда успешно отправлена, иначе False.

        Raises:
            ConfigException: Если не указаны допустимые границы угла поворота сервопривода.
            ValueError: Если угол выходит за пределы допустимого диапазона (min до max градусов).
        """
        min_angle = CONFIG.get('servo', {}).get('min', None)
        max_angle = CONFIG.get('servo', {}).get('max', None)
        if min_angle is None or max_angle is None:
            raise ConfigException("Не указаны допустимые границы угла поворота сервопривода")
        if not (min_angle <= angle <= max_angle):
            raise ValueError(f"Угол должен быть в диапазоне от {min_angle} до {max_angle} градусов")
        
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(self.__servo_socket)
                client.sendall(f"{angle} {priority.value}\n".encode('utf-8'))
            return True
        except:
            return False